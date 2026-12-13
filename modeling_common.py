import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_scenario_rules(path=None):
    if path is None:
        return {"entrypoints": {}, "operation_rules": []}
    with Path(path).open(encoding="utf-8") as source:
        rules = json.load(source)
    return {
        "entrypoints": rules.get("entrypoints", {}),
        "operation_rules": rules.get("operation_rules", []),
    }


def load_filtered_inputs(source_dir, warmup_seconds, include_service_samples=False):
    source_dir = Path(source_dir)
    arrivals = pd.read_csv(source_dir / "request_arrivals.csv", dtype={"trace_id": str})
    rpc = pd.read_csv(source_dir / "rpc_overhead_samples.csv", dtype={"trace_id": str})
    service_samples = None
    if include_service_samples:
        service_samples = pd.read_csv(source_dir / "service_time_samples.csv", dtype={"trace_id": str})

    initial_count = len(arrivals)
    arrivals = arrivals.loc[
        (arrivals["relative_time_s"] >= warmup_seconds)
        & (arrivals["response_ms"] > arrivals["webui_local_ms"])
    ].copy()
    filtered_count = len(arrivals)
    trace_ids = set(arrivals["trace_id"])
    rpc = rpc.loc[rpc["trace_id"].isin(trace_ids)].copy()
    if service_samples is not None:
        service_samples = service_samples.loc[service_samples["trace_id"].isin(trace_ids)].copy()

    return {
        "arrivals": arrivals,
        "rpc": rpc,
        "service_samples": service_samples,
        "initial_count": initial_count,
        "filtered_count": filtered_count,
    }


def assign_scenarios(arrivals, rpc, rules):
    operations = rpc.groupby("trace_id")["callee_operation"].agg(set).to_dict()
    scenarios = {}
    unknown = []
    for row in arrivals.itertuples():
        entrypoint = row.entrypoint.split("servlet.")[-1]
        scenario = rules["entrypoints"].get(entrypoint, entrypoint)
        called = operations.get(row.trace_id, set())
        for rule in rules["operation_rules"]:
            if rule.get("entrypoint") != entrypoint:
                continue
            if any(value.endswith(rule["callee_suffix"]) for value in called):
                scenario = rule["scenario"]
                break
        if scenario in rules.get("unclassified_values", []):
            unknown.append(row.trace_id)
        else:
            scenarios[row.trace_id] = scenario
    return scenarios, unknown


def fit_lognorm(values_ms):
    values_s = np.asarray(values_ms, dtype=float) / 1000
    values_s = values_s[np.isfinite(values_s) & (values_s > 0)]
    if not len(values_s):
        raise ValueError("No positive samples for distribution fitting")
    if len(values_s) == 1 or np.all(values_s == values_s[0]):
        return {
            "distribution": "gaussian",
            "args": {"mean": float(values_s[0]), "sd": 0.0},
        }
    logs = np.log(values_s)
    return {
        "distribution": "lognorm",
        "args": {"mu": float(logs.mean()), "sigma": float(logs.std())},
    }


QUANTILE_EDGES = np.array([
    0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
    0.975, 0.99, 0.995, 0.999, 1.0,
])


def fit_quantile_mixture(values_ms, seed):
    values_s = np.asarray(values_ms, dtype=float) / 1000
    values_s = values_s[np.isfinite(values_s) & (values_s > 0)]
    if not len(values_s):
        raise ValueError("No positive samples for distribution fitting")
    if len(values_s) == 1 or np.all(values_s == values_s[0]):
        return {
            "distribution": "gaussian",
            "args": {"mean": float(values_s[0]), "sd": 0.0, "seed": seed},
        }

    quantiles = np.quantile(values_s, QUANTILE_EDGES)
    components = []
    for index in range(len(QUANTILE_EDGES) - 1):
        if index == len(QUANTILE_EDGES) - 2:
            bin_values = values_s[(values_s >= quantiles[index]) & (values_s <= quantiles[index + 1])]
        else:
            bin_values = values_s[(values_s >= quantiles[index]) & (values_s < quantiles[index + 1])]
        if not len(bin_values):
            continue
        mean = float(bin_values.mean())
        sd = min(max(float(bin_values.std()), 1e-12), mean / 20)
        components.append({
            "distribution": "gaussian",
            "weight": len(bin_values) / len(values_s),
            "args": {"mean": mean, "sd": sd, "seed": seed + len(components)},
        })
    return {"distribution": "mixture", "args": components}


def distribution_mean(distribution):
    kind = distribution["distribution"]
    if kind == "gaussian":
        return float(distribution["args"]["mean"])
    if kind == "lognorm":
        args = distribution["args"]
        return float(math.exp(args["mu"] + args["sigma"] ** 2 / 2))
    if kind == "mixture":
        return float(sum(
            component["weight"] * distribution_mean(component)
            for component in distribution["args"]
        ))
    raise ValueError(f"Unsupported distribution: {kind}")


def distribution_quantiles(distribution):
    normal = NormalDist()
    kind = distribution["distribution"]
    if kind == "gaussian":
        args = distribution["args"]
        return {
            "p50": args["mean"] + args["sd"] * normal.inv_cdf(0.5),
            "p95": args["mean"] + args["sd"] * normal.inv_cdf(0.95),
            "p99": args["mean"] + args["sd"] * normal.inv_cdf(0.99),
        }
    if kind == "mixture":
        components = distribution["args"]
        high = max(component["args"]["mean"] + 10 * component["args"]["sd"] for component in components)

        def cdf(value):
            result = 0.0
            for component in components:
                args = component["args"]
                if args["sd"] == 0:
                    probability = float(value >= args["mean"])
                else:
                    probability = normal.cdf((value - args["mean"]) / args["sd"])
                result += component["weight"] * probability
            return result

        quantiles = {}
        for q, name in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99")):
            low, upper = 0.0, high
            for _ in range(70):
                middle = (low + upper) / 2
                if cdf(middle) < q:
                    low = middle
                else:
                    upper = middle
            quantiles[name] = (low + upper) / 2
        return quantiles
    args = distribution["args"]
    return {
        f"p{int(q * 100)}": math.exp(args["mu"] + args["sigma"] * normal.inv_cdf(q))
        for q in (0.5, 0.95, 0.99)
    }


def fit_diagnostics(values_ms, distribution):
    values_s = np.asarray(values_ms, dtype=float) / 1000
    values_s = values_s[np.isfinite(values_s) & (values_s > 0)]
    empirical = {
        "mean": float(values_s.mean()),
        "p50": float(np.quantile(values_s, 0.5)),
        "p95": float(np.quantile(values_s, 0.95)),
        "p99": float(np.quantile(values_s, 0.99)),
    }
    fitted = {"mean": distribution_mean(distribution), **distribution_quantiles(distribution)}
    return {
        "sample_count": len(values_s),
        "empirical_s": empirical,
        "fitted_s": fitted,
        "relative_error": {
            key: (fitted[key] - empirical[key]) / empirical[key]
            for key in empirical
        },
    }


def fit_payload(samples_ms):
    values_s = np.asarray(samples_ms, dtype=float) / 1000
    distribution = fit_lognorm(samples_ms)
    return {
        "sample_count": len(values_s),
        **distribution,
        "empirical_quantiles_s": {
            "p50": float(np.quantile(values_s, 0.5)),
            "p95": float(np.quantile(values_s, 0.95)),
            "p99": float(np.quantile(values_s, 0.99)),
        },
        "fitted_quantiles_s": distribution_quantiles(distribution),
    }


def unix_timestamps(series):
    return pd.to_datetime(series, utc=True).map(lambda value: value.timestamp())
