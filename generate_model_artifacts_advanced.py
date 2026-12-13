import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from generate_model_artifacts import (
    add_rpc_metrics,
    apply_deployment,
    apply_trace_rules,
    build_tree,
    call_statistics,
    concurrency_summary,
    infer_rpc_roles,
    load_deployment_rules,
    prepare_samples,
    response_stats,
)
from modeling_common import (
    assign_scenarios,
    distribution_mean,
    fit_lognorm,
    load_scenario_rules,
    unix_timestamps,
    write_json,
)


ZERO_DELAY = {"distribution": "constant", "args": {"value": 1e-6}}
QUANTILE_EDGES = np.array([
    0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
    0.975, 0.99, 0.995, 0.999, 1.0,
])


def positive_seconds(values_ms):
    values_s = np.asarray(values_ms, dtype=float) / 1000
    return values_s[np.isfinite(values_s) & (values_s > 0)]


def fit_quantile_mixture(values_ms, seed, sd_cap_divisor):
    values_s = positive_seconds(values_ms)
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
        sd = min(max(float(bin_values.std()), 1e-12), mean / sd_cap_divisor)
        components.append({
            "distribution": "gaussian",
            "weight": len(bin_values) / len(values_s),
            "args": {"mean": mean, "sd": sd, "seed": seed + len(components)},
        })
    return {"distribution": "mixture", "args": components}


def distribution_cdf(distribution, value):
    normal = NormalDist()
    kind = distribution["distribution"]
    if kind == "gaussian":
        args = distribution["args"]
        if args["sd"] == 0:
            return float(value >= args["mean"])
        return normal.cdf((value - args["mean"]) / args["sd"])
    if kind == "mixture":
        components = distribution["args"]
        weight_sum = sum(component["weight"] for component in components)
        return sum(
            component["weight"] * distribution_cdf(component, value)
            for component in components
        ) / weight_sum
    if kind == "lognorm":
        if value <= 0:
            return 0.0
        args = distribution["args"]
        return normal.cdf((math.log(value) - args["mu"]) / args["sigma"])
    raise ValueError(f"Unsupported distribution: {kind}")


def distribution_quantiles(distribution):
    probabilities = (0.5, 0.9, 0.95, 0.99)
    if distribution["distribution"] == "lognorm":
        normal = NormalDist()
        args = distribution["args"]
        return {
            f"p{int(q * 100)}": math.exp(args["mu"] + args["sigma"] * normal.inv_cdf(q))
            for q in probabilities
        }

    components = (
        distribution["args"]
        if distribution["distribution"] == "mixture"
        else [distribution]
    )
    high = max(component["args"]["mean"] + 10 * component["args"]["sd"] for component in components)
    high = max(high, 1e-12)
    result = {}
    for q in probabilities:
        low, upper = 0.0, high
        while distribution_cdf(distribution, upper) < q:
            upper *= 2
        for _ in range(70):
            middle = (low + upper) / 2
            if distribution_cdf(distribution, middle) < q:
                low = middle
            else:
                upper = middle
        result[f"p{int(q * 100)}"] = (low + upper) / 2
    return result


def fit_diagnostics(values_ms, distribution):
    values_s = positive_seconds(values_ms)
    empirical = {
        "mean": float(values_s.mean()),
        **{name: float(np.quantile(values_s, q)) for name, q in (
            ("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99)
        )},
    }
    fitted = {"mean": distribution_mean(distribution), **distribution_quantiles(distribution)}
    return {
        "sample_count": len(values_s),
        "empirical_s": empirical,
        "fitted_s": fitted,
        "relative_error": {
            key: (fitted[key] - empirical[key]) / max(abs(empirical[key]), 1e-12)
            for key in empirical
        },
    }


def fit_score(diagnostics):
    return float(np.mean([
        diagnostics["relative_error"][metric] ** 2
        for metric in ("mean", "p50", "p90", "p95", "p99")
    ]))


def fit_distribution(samples_ms, seed, kind, sd_cap_divisor, sd_cap_grid):
    if kind == "lognorm":
        distribution = fit_lognorm(samples_ms)
        distribution["args"]["seed"] = seed
        return distribution, fit_diagnostics(samples_ms, distribution)

    divisors = sd_cap_grid or [sd_cap_divisor]
    candidates = []
    for divisor in divisors:
        distribution = fit_quantile_mixture(samples_ms, seed, divisor)
        diagnostics = fit_diagnostics(samples_ms, distribution)
        candidates.append((fit_score(diagnostics), divisor, distribution, diagnostics))
    score, divisor, distribution, diagnostics = min(candidates, key=lambda item: (item[0], item[1]))
    diagnostics["sd_cap_selection"] = {
        "selected_divisor": divisor,
        "selection_scope": "marginal distribution fit; not end-to-end TTR optimization",
        "score_mean_squared_relative_error": score,
        "candidates": [
            {"divisor": candidate_divisor, "score": candidate_score}
            for candidate_score, candidate_divisor, _, _ in candidates
        ],
    }
    return distribution, diagnostics


def generate_service_times(service_samples, seed, required_services, distribution_kind, sd_cap_divisor, sd_cap_grid):
    result = {}
    services = sorted(set(required_services or ()) | set(service_samples["service"].unique()))
    for index, service in enumerate(services):
        group = service_samples.loc[service_samples["service"] == service]
        samples = group["local_service_ms"]
        if samples.empty:
            result[service] = {
                "status": "no_trace_samples",
                "mec": None,
                "cloud": None,
                "max_processes": None,
            }
            continue
        distribution, diagnostics = fit_distribution(
            samples, seed + index, distribution_kind, sd_cap_divisor, sd_cap_grid
        )
        concurrency = concurrency_summary(group)
        result[service] = {
            "mec": distribution,
            "cloud": distribution,
            "max_processes": max(1, concurrency["observed_max_active_requests"]),
            "concurrency": concurrency,
            "fit": diagnostics,
        }
    return result


def trace_edge_signatures(roots, rpc):
    trace_ids = [str(value) for value in roots["trace_id"]]
    edges = sorted(set(zip(rpc["caller_service"], rpc["callee_service"])))
    counts = {trace_id: Counter() for trace_id in trace_ids}
    for row in rpc.itertuples():
        trace_id = str(row.trace_id)
        if trace_id in counts:
            counts[trace_id][(row.caller_service, row.callee_service)] += 1
    return {
        trace_id: tuple(counts[trace_id][edge] for edge in edges)
        for trace_id in trace_ids
    }, edges


def select_signature_variants(roots, rpc, max_variants, min_variant_count):
    signatures, edges = trace_edge_signatures(roots, rpc)
    frequencies = Counter(signatures.values())
    total_calls = {signature: sum(signature) for signature in frequencies}
    unique_signatures = sorted(frequencies)
    if len(unique_signatures) <= 1:
        return signatures, edges, unique_signatures, frequencies

    def signature_at_quantile(q):
        target = float(np.quantile([total_calls[signatures[trace_id]] for trace_id in signatures], q))
        return min(
            unique_signatures,
            key=lambda signature: (
                abs(total_calls[signature] - target),
                -frequencies[signature],
                signature,
            ),
        )

    mandatory = []
    for signature in (
        signature_at_quantile(0.5),
        signature_at_quantile(0.95),
        signature_at_quantile(0.99),
        max(unique_signatures, key=lambda item: (frequencies[item], -total_calls[item], item)),
    ):
        if signature not in mandatory:
            mandatory.append(signature)

    selected = mandatory[:max_variants]
    frequent = sorted(
        unique_signatures,
        key=lambda signature: (-frequencies[signature], total_calls[signature], signature),
    )
    for signature in frequent:
        if len(selected) >= max_variants:
            break
        if signature not in selected and frequencies[signature] >= min_variant_count:
            selected.append(signature)
    if not selected:
        selected = [frequent[0]]

    assignments = {}
    distances = {}
    for trace_id, signature in signatures.items():
        chosen = min(
            selected,
            key=lambda candidate: (
                sum(abs(left - right) for left, right in zip(signature, candidate)),
                abs(total_calls[signature] - total_calls[candidate]),
                -frequencies[candidate],
                candidate,
            ),
        )
        assignments[trace_id] = chosen
        distances[trace_id] = sum(abs(left - right) for left, right in zip(signature, chosen))
    return assignments, edges, selected, frequencies, distances, signatures


def assign_fanout_variants(arrivals, rpc, scenarios_by_trace, mode, max_variants, min_variant_count):
    if mode == "median":
        return dict(scenarios_by_trace), {}, {
            "mode": "median",
            "base_scenario_count": len(set(scenarios_by_trace.values())),
            "model_scenario_count": len(set(scenarios_by_trace.values())),
        }

    data = arrivals.copy()
    data["base_scenario"] = data["trace_id"].map(scenarios_by_trace)
    variant_by_trace = {}
    specs = {}
    report = {
        "mode": "variants",
        "max_variants_per_base_scenario": max_variants,
        "min_frequent_signature_count": min_variant_count,
        "base_scenario_count": data["base_scenario"].nunique(),
        "scenarios": [],
    }

    for base_scenario, roots in data.groupby("base_scenario", sort=True):
        scenario_rpc = rpc.loc[rpc["trace_id"].isin(set(roots["trace_id"]))]
        result = select_signature_variants(roots, scenario_rpc, max_variants, min_variant_count)
        if len(result) == 4:
            assignments, edges, selected, frequencies = result
            distances = {str(trace_id): 0 for trace_id in roots["trace_id"]}
            source_signatures = assignments
        else:
            assignments, edges, selected, frequencies, distances, source_signatures = result

        if len(selected) == 1:
            names = {selected[0]: base_scenario}
        else:
            ordered = sorted(selected, key=lambda signature: (sum(signature), signature))
            names = {
                signature: f"{base_scenario}::fanout-{index:02d}"
                for index, signature in enumerate(ordered, start=1)
            }

        for signature in selected:
            name = names[signature]
            exact_count = frequencies[signature]
            assigned_traces = [
                trace_id for trace_id, chosen in assignments.items() if chosen == signature
            ]
            signature_edges = [
                {"caller": caller, "callee": callee, "calls": count}
                for (caller, callee), count in zip(edges, signature)
            ]
            specs[name] = {
                "base_scenario": base_scenario,
                "signature": signature_edges,
                "source_signature_count": len(frequencies),
                "exact_source_requests": exact_count,
                "assigned_requests": len(assigned_traces),
                "mean_assignment_l1_calls": float(np.mean([distances[trace_id] for trace_id in assigned_traces])),
            }
            for trace_id in assigned_traces:
                variant_by_trace[trace_id] = name

        exact_coverage = sum(frequencies[signature] for signature in selected) / len(roots)
        report["scenarios"].append({
            "name": base_scenario,
            "request_count": len(roots),
            "observed_unique_signatures": len(frequencies),
            "modelled_variants": len(selected),
            "exact_signature_coverage": exact_coverage,
            "mean_assignment_l1_calls": float(np.mean(list(distances.values()))),
        })

    report["model_scenario_count"] = len(specs)
    report["exact_signature_coverage"] = float(np.mean([
        scenario["exact_signature_coverage"] for scenario in report["scenarios"]
    ]))
    return variant_by_trace, specs, report


def generate_call_graph(arrivals, rpc, scenarios_by_trace, unknown, source_name, warmup_seconds, excluded, specs, fanout_report):
    data = arrivals.copy()
    data["scenario"] = data["trace_id"].map(scenarios_by_trace)
    scenarios = []
    for name, roots in data.groupby("scenario", sort=True):
        scenario_rpc = rpc.loc[rpc["trace_id"].isin(set(roots["trace_id"]))]
        calls = call_statistics(scenario_rpc, roots)
        spec = specs.get(name)
        if spec:
            modelled = {
                (edge["caller"], edge["callee"]): edge["calls"]
                for edge in spec["signature"]
            }
            for call in calls:
                call["modelled_calls"] = modelled.get((call["caller"], call["callee"]), 0)
        scenario = {"name": name, "calls": calls}
        if spec:
            scenario.update({
                "base_scenario": spec["base_scenario"],
                "fanout_variant": {
                    "signature": spec["signature"],
                    "source_signature_count": spec["source_signature_count"],
                    "exact_source_requests": spec["exact_source_requests"],
                    "assigned_requests": spec["assigned_requests"],
                    "mean_assignment_l1_calls": spec["mean_assignment_l1_calls"],
                },
            })
        scenarios.append(scenario)
    return {
        "schema_version": 2,
        "source_dataset": source_name,
        "warmup_seconds": warmup_seconds,
        "excluded_before_classification": excluded,
        "unclassified_requests": len(unknown),
        "scenario_count": len(scenarios),
        "fanout": fanout_report,
        "scenarios": scenarios,
    }


def generate_workload(arrivals, scenarios_by_trace, source_name, warmup_seconds, excluded, specs, fanout_report):
    data = arrivals.copy()
    data["scenario"] = data["trace_id"].map(scenarios_by_trace)
    data = data.dropna(subset=["scenario"])
    data["timestamp_unix"] = unix_timestamps(data["timestamp_utc"])
    data = data.sort_values("timestamp_unix")
    if len(data) < 2:
        raise ValueError("At least two classified root requests are required")
    names = sorted(data["scenario"].unique())
    workflow_ids = {name: index for index, name in enumerate(names, start=1)}
    observation_seconds = float(data["relative_time_s"].iloc[-1] - data["relative_time_s"].iloc[0])
    if observation_seconds <= 0:
        raise ValueError("The replay observation interval must be positive")
    scenarios = []
    for name, roots in data.groupby("scenario", sort=True):
        duration = float(roots["relative_time_s"].max() - roots["relative_time_s"].min())
        scenario = {
            "workflow_id": workflow_ids[name],
            "name": name,
            "request_count": len(roots),
            "observed_request_rate_per_s": (len(roots) - 1) / duration if duration > 0 else 0.0,
            "response": response_stats(roots),
        }
        if name in specs:
            scenario["base_scenario"] = specs[name]["base_scenario"]
            scenario["fanout_signature"] = specs[name]["signature"]
        scenarios.append(scenario)
    metadata = {
        "schema_version": 2,
        "source_dataset": source_name,
        "warmup_seconds": warmup_seconds,
        "excluded_requests": excluded,
        "request_count": len(data),
        "observed_request_rate_per_s": (len(data) - 1) / observation_seconds,
        "start_time_unix": float(data["timestamp_unix"].iloc[0]),
        "duration_seconds": observation_seconds + float(data["response_ms"].max()) / 1000 + 20,
        "workflow_ids": workflow_ids,
        "base_scenario_count": fanout_report["base_scenario_count"],
        "fanout": fanout_report,
        "replay_file": "all-scenarios.csv",
        "response": response_stats(data),
        "scenarios": scenarios,
    }
    replay = pd.DataFrame({
        "Generation.Time": data["timestamp_unix"],
        "Workflow.Type.ID": data["scenario"].map(workflow_ids),
        "Customer.ID": 1,
    })
    return metadata, replay


def fit_network_distribution(samples_ms, seed, kind, sd_cap_divisor, sd_cap_grid):
    distribution, diagnostics = fit_distribution(
        samples_ms, seed, kind, sd_cap_divisor, sd_cap_grid
    )
    return {
        "method": "effective round-trip overhead / one-way divisor",
        **distribution,
        "fit": diagnostics,
    }


def load_k6_points(path, metric):
    path = Path(path)
    records = []
    if path.suffix.lower() == ".csv":
        source = pd.read_csv(path)
        time_column = next((name for name in ("time", "timestamp", "unix_timestamp") if name in source), None)
        value_column = next((name for name in ("value", "duration_ms", metric) if name in source), None)
        if not time_column or not value_column:
            raise ValueError("K6 CSV needs time/timestamp and value/duration_ms columns")
        for row in source.itertuples():
            records.append({
                "time": getattr(row, time_column),
                "value": getattr(row, value_column),
                "expected_response": getattr(row, "expected_response", True),
            })
    else:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    try:
                        document = json.loads(line + source.read())
                    except json.JSONDecodeError:
                        raise ValueError(f"Invalid K6 JSON at line {line_number}: {error}") from error
                    if isinstance(document, dict) and "metrics" in document:
                        raise ValueError(
                            "K6 summary JSON is insufficient for external latency calibration; "
                            "use per-request output from k6 --out json=<file>"
                        ) from error
                    raise ValueError("Expected newline-delimited per-request K6 JSON") from error
                if record.get("type") != "Point" or record.get("metric") != metric:
                    continue
                data = record.get("data", {})
                tags = data.get("tags", {})
                records.append({
                    "time": data.get("time"),
                    "value": data.get("value"),
                    "expected_response": tags.get("expected_response", True),
                })
    points = []
    for record in records:
        expected = str(record["expected_response"]).lower() not in {"false", "0", "none"}
        if not expected or record["time"] is None or record["value"] is None:
            continue
        time_value = record["time"]
        if isinstance(time_value, (int, float)):
            numeric = float(time_value)
            if numeric > 1e17:
                timestamp = numeric / 1e9
            elif numeric > 1e14:
                timestamp = numeric / 1e6
            elif numeric > 1e11:
                timestamp = numeric / 1e3
            else:
                timestamp = numeric
        else:
            timestamp = pd.Timestamp(time_value)
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("UTC")
            timestamp = timestamp.timestamp()
        duration_ms = float(record["value"])
        if math.isfinite(timestamp) and math.isfinite(duration_ms) and duration_ms > 0:
            points.append({"timestamp_unix": timestamp, "duration_ms": duration_ms})
    if not points:
        raise ValueError(
            f"No usable per-request '{metric}' points in {path}. "
            "K6 summary JSON is insufficient; use k6 --out json=<file>."
        )
    return pd.DataFrame(points)


def calibrate_external_latency(roots, k6_points, tolerance_ms, min_match_rate, max_negative_rate, one_way_divisor, seed, kind, sd_cap_divisor, sd_cap_grid):
    root_data = roots.copy()
    root_data["timestamp_unix"] = unix_timestamps(root_data["timestamp_utc"])
    root_data = root_data.sort_values("timestamp_unix").reset_index(drop=True)
    root_times = root_data["timestamp_unix"].to_numpy(dtype=float)
    k6 = k6_points.sort_values("timestamp_unix").reset_index(drop=True)
    tolerance_s = tolerance_ms / 1000
    candidates = []
    for k6_index, row in k6.iterrows():
        estimated_start = row["timestamp_unix"] - row["duration_ms"] / 1000
        left = np.searchsorted(root_times, estimated_start - tolerance_s, side="left")
        right = np.searchsorted(root_times, estimated_start + tolerance_s, side="right")
        for root_index in range(left, right):
            distance = abs(root_times[root_index] - estimated_start)
            candidates.append((distance, k6_index, root_index))
    candidates.sort()

    matched_k6 = set()
    matched_roots = set()
    matches = []
    for distance, k6_index, root_index in candidates:
        if k6_index in matched_k6 or root_index in matched_roots:
            continue
        matched_k6.add(k6_index)
        matched_roots.add(root_index)
        matches.append((k6_index, root_index, distance))

    match_rate = len(matches) / len(k6)
    if match_rate < min_match_rate:
        raise ValueError(
            f"K6/Kieker match rate {match_rate:.1%} is below required {min_match_rate:.1%}; "
            "check that both files belong to the same run and increase --k6-match-tolerance-ms only if justified"
        )
    residuals = []
    for k6_index, root_index, _ in matches:
        residuals.append(
            float(k6.at[k6_index, "duration_ms"] - root_data.at[root_index, "response_ms"])
        )
    residuals = np.asarray(residuals, dtype=float)
    negative_rate = float(np.mean(residuals <= 0)) if len(residuals) else 1.0
    if negative_rate > max_negative_rate:
        raise ValueError(
            f"Non-positive external residual rate {negative_rate:.1%} exceeds {max_negative_rate:.1%}; "
            "request matching or measurement boundaries are unreliable"
        )
    positive = residuals[residuals > 0]
    one_way = fit_network_distribution(
        positive / one_way_divisor, seed, kind, sd_cap_divisor, sd_cap_grid
    )
    one_way["method"] = (
        "one-to-one nearest estimated request start match; "
        f"(k6_duration_ms - kieker_root_response_ms) / {one_way_divisor:g}"
    )
    return {
        "status": "calibrated",
        "source": "per-request k6 output matched to Kieker roots",
        "k6_point_count": len(k6),
        "matched_request_count": len(matches),
        "match_rate": match_rate,
        "match_tolerance_ms": tolerance_ms,
        "nonpositive_residual_count": int(np.sum(residuals <= 0)),
        "nonpositive_residual_rate": negative_rate,
        "one_way": one_way,
    }


def generate_network_model(arrivals, rpc, args, sd_cap_grid):
    overhead = rpc["rpc_overhead_ms"].to_numpy(dtype=float)
    positive_overhead = overhead[np.isfinite(overhead) & (overhead > 0)]
    if not len(positive_overhead):
        raise ValueError("No positive RPC-overhead samples for internal latency fitting")
    internal = fit_network_distribution(
        positive_overhead / args.one_way_divisor,
        args.seed + 1,
        args.distribution,
        args.sd_cap_divisor,
        sd_cap_grid,
    )
    internal["method"] = f"rpc_overhead_ms / {args.one_way_divisor:g}; pooled across all internal RPC edges"
    internal_payload = {
        "status": "calibrated_from_kieker",
        "sample_count": len(overhead),
        "positive_sample_count": len(positive_overhead),
        "nonpositive_sample_count": int(np.sum(~np.isfinite(overhead) | (overhead <= 0))),
        "kind": "effective internal RPC overhead, not independently measured RTT",
        "one_way": internal,
    }
    warnings = []
    if args.external_k6:
        points = load_k6_points(args.external_k6, args.k6_metric)
        external_payload = calibrate_external_latency(
            arrivals,
            points,
            args.k6_match_tolerance_ms,
            args.min_k6_match_rate,
            args.max_external_negative_rate,
            args.one_way_divisor,
            args.seed + 2,
            args.distribution,
            args.sd_cap_divisor,
            sd_cap_grid,
        )
    else:
        external_payload = {
            "status": "not_calibrated",
            "kind": "external client-to-cluster path; internal RPC samples must not be reused here",
            "one_way": ZERO_DELAY,
        }
        warnings.append(
            "External client-to-cluster latency is set to 1E-6 because no per-request k6 output was supplied"
        )

    external = external_payload["one_way"]
    external_distribution = {
        "distribution": external["distribution"],
        "args": external["args"],
    }
    internal_distribution = {
        "distribution": internal["distribution"],
        "args": internal["args"],
    }
    return {
        "schema_version": 2,
        "source_dataset": args.input.name,
        "warmup_seconds": args.warmup_seconds,
        "sample_count": len(overhead),
        "kind": "separate internal RPC and external client-to-cluster latency models",
        "one_way": internal,
        "internal_rpc": internal_payload,
        "external_client": external_payload,
        "customer_location_id": 0,
        "cluster_location_id": 1,
        "latency_models": [
            [ZERO_DELAY, external_distribution],
            [internal_distribution],
        ],
        "compatibility": {
            "one_way": "alias of internal_rpc.one_way for schema-v1 readers; use latency_models for new configurations"
        },
        "warnings": warnings,
    }, warnings


def parse_sd_grid(value):
    if not value:
        return None
    divisors = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not divisors or any(divisor <= 0 for divisor in divisors):
        raise ValueError("--sd-cap-grid must contain positive comma-separated numbers")
    return divisors


def parse_args():
    parser = argparse.ArgumentParser(description="Generate advanced model artifacts from universal Kieker CSV")
    parser.add_argument("input", type=Path)
    parser.add_argument("--trace-rules", type=Path)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--scenario-rules", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-seconds", type=float, default=0.0)
    parser.add_argument("--start-time-unix", type=float)
    parser.add_argument("--end-time-unix", type=float)
    parser.add_argument("--clock-skew-tolerance-ms", type=float, default=10.0)
    parser.add_argument("--one-way-divisor", type=float, default=2.0)
    parser.add_argument("--distribution", choices=("quantile-mixture", "lognorm"), default="quantile-mixture")
    parser.add_argument("--sd-cap-divisor", type=float, default=20.0)
    parser.add_argument("--sd-cap-grid", help="Comma-separated divisors selected by marginal fit error, not TTR")
    parser.add_argument("--fanout-mode", choices=("median", "variants"), default="variants")
    parser.add_argument("--max-fanout-variants", type=int, default=8)
    parser.add_argument("--min-fanout-variant-count", type=int, default=5)
    parser.add_argument("--external-k6", type=Path, help="Per-request k6 JSON/NDJSON or CSV, not summary JSON")
    parser.add_argument("--k6-metric", default="http_req_duration")
    parser.add_argument("--k6-match-tolerance-ms", type=float, default=100.0)
    parser.add_argument("--min-k6-match-rate", type=float, default=0.8)
    parser.add_argument("--max-external-negative-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


def validate_args(args):
    if bool(args.trace_rules) == bool(args.deployment):
        raise ValueError("Specify exactly one of --trace-rules or --deployment")
    if args.clock_skew_tolerance_ms < 0:
        raise ValueError("clock-skew-tolerance-ms must be non-negative")
    if args.one_way_divisor <= 0:
        raise ValueError("one-way-divisor must be positive")
    if args.sd_cap_divisor <= 0:
        raise ValueError("sd-cap-divisor must be positive")
    if args.max_fanout_variants < 1 or args.min_fanout_variant_count < 1:
        raise ValueError("fanout variant limits must be positive")
    if args.k6_match_tolerance_ms <= 0:
        raise ValueError("k6-match-tolerance-ms must be positive")
    if not 0 < args.min_k6_match_rate <= 1:
        raise ValueError("min-k6-match-rate must be in (0, 1]")
    if not 0 <= args.max_external_negative_rate < 1:
        raise ValueError("max-external-negative-rate must be in [0, 1)")
    grid = parse_sd_grid(args.sd_cap_grid)
    if grid and args.distribution != "quantile-mixture":
        raise ValueError("--sd-cap-grid requires --distribution quantile-mixture")
    return grid


def main():
    args = parse_args()
    sd_cap_grid = validate_args(args)
    df = pd.read_csv(args.input, dtype={"trace_id": "string", "hostname": "string", "operation": "string"})
    auto_mode = args.deployment is not None
    if auto_mode:
        deployment_rules = load_deployment_rules(args.deployment)
        df = apply_deployment(df, deployment_rules)
        root_rule = {"eoi": 0, "ess": 0}
        required_services = deployment_rules["all_services"]
    else:
        trace_rules = json.loads(args.trace_rules.read_text(encoding="utf-8"))
        df = apply_trace_rules(df, trace_rules)
        root_rule = trace_rules.get("root", {})
        required_services = None

    all_roots = df.loc[
        (df["kind"] == "entrypoint")
        & (df["eoi"] == root_rule.get("eoi", 0))
        & (df["ess"] == root_rule.get("ess", 0))
    ].copy()
    if all_roots.empty:
        raise ValueError("No entrypoint roots found")
    initial_root_count = len(all_roots)
    first_root_tin = int(args.start_time_unix * 1e9) if args.start_time_unix is not None else int(all_roots["tin_ns"].min())
    if args.end_time_unix is not None and args.end_time_unix * 1e9 <= first_root_tin:
        raise ValueError("end-time-unix must be greater than start-time-unix")
    warmup_roots = all_roots.loc[all_roots["tin_ns"] >= first_root_tin + args.warmup_seconds * 1e9]
    if args.end_time_unix is not None:
        warmup_roots = warmup_roots.loc[warmup_roots["tin_ns"] <= args.end_time_unix * 1e9]
    if warmup_roots.empty:
        raise ValueError("No roots remain after time-window filtering")
    df = df.loc[df["trace_id"].isin(set(warmup_roots["trace_id"]))].copy()

    df, children = build_tree(df, int(args.clock_skew_tolerance_ms * 1e6))
    if auto_mode:
        df = infer_rpc_roles(df)
    rpc_parent = add_rpc_metrics(df, children)
    arrivals, rpc, service_samples, excluded = prepare_samples(
        df, rpc_parent, root_rule, first_root_tin, args.warmup_seconds, initial_root_count
    )
    scenario_rules = load_scenario_rules(args.scenario_rules)
    base_scenarios, unknown = assign_scenarios(arrivals, rpc, scenario_rules)
    classified_ids = set(base_scenarios)
    arrivals = arrivals.loc[arrivals["trace_id"].isin(classified_ids)].copy()
    rpc = rpc.loc[rpc["trace_id"].isin(classified_ids)].copy()
    service_samples = service_samples.loc[service_samples["trace_id"].isin(classified_ids)].copy()
    if arrivals.empty:
        raise ValueError("No classified roots remain")

    scenarios_by_trace, variant_specs, fanout_report = assign_fanout_variants(
        arrivals,
        rpc,
        base_scenarios,
        args.fanout_mode,
        args.max_fanout_variants,
        args.min_fanout_variant_count,
    )
    source_name = args.input.name
    args.output_dir.mkdir(parents=True, exist_ok=True)

    graph = generate_call_graph(
        arrivals, rpc, scenarios_by_trace, unknown, source_name,
        args.warmup_seconds, excluded, variant_specs, fanout_report,
    )
    write_json(args.output_dir / "call_graph.json", graph)
    network, network_warnings = generate_network_model(arrivals, rpc, args, sd_cap_grid)
    write_json(args.output_dir / "network_model.json", network)
    write_json(args.output_dir / "service_times.json", generate_service_times(
        service_samples,
        args.seed,
        required_services,
        args.distribution,
        args.sd_cap_divisor,
        sd_cap_grid,
    ))
    workload, replay = generate_workload(
        arrivals, scenarios_by_trace, source_name, args.warmup_seconds,
        excluded, variant_specs, fanout_report,
    )
    write_json(args.output_dir / "workload.json", workload)
    replay.to_csv(args.output_dir / "all-scenarios.csv", index=False, float_format="%.9f")
    write_json(args.output_dir / "generation_report.json", {
        "schema_version": 1,
        "generator": Path(__file__).name,
        "source_dataset": source_name,
        "parameters": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "output_dir"
        },
        "initial_root_count": initial_root_count,
        "classified_request_count": len(arrivals),
        "unclassified_request_count": len(unknown),
        "model_workflow_count": len(workload["workflow_ids"]),
        "fanout": fanout_report,
        "warnings": network_warnings,
        "limitations": [
            "max_processes is an observed concurrency lower bound, not a measured pool limit",
            "service-time distributions remain pooled by microservice for KubeTwin compatibility",
            "sd-cap-grid optimizes marginal fits and must be followed by end-to-end validation",
            "fanout variants approximate empirical signatures with a bounded number of KubeTwin workflows",
        ],
    })
    print(
        f"Generated {workload['request_count']} requests, "
        f"{len(workload['workflow_ids'])} workflows in {args.output_dir}"
    )
    for warning in network_warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
