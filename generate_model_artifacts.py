import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from modeling_common import (
    assign_scenarios, fit_diagnostics, fit_lognorm, fit_quantile_mixture,
    load_scenario_rules, unix_timestamps, write_json,
)


def short_operation(operation):
    return operation.split("(", 1)[0].split()[-1]


def apply_trace_rules(df, rules):
    prefixes = [
        (service, prefix)
        for service, values in rules.get("services", {}).items()
        for prefix in values
    ]

    def service_for(hostname):
        for service, prefix in prefixes:
            if hostname.startswith(prefix):
                return service
        return "unknown"

    def kind_for(operation):
        for rule in rules.get("operation_kinds", []):
            if rule["contains"] in operation:
                return rule["kind"]
        return "internal"

    df["service"] = df["hostname"].map(service_for)
    df["kind"] = df["operation"].map(kind_for)
    df["operation_short"] = df["operation"].map(short_operation)
    return df


def load_deployment_rules(path):
    documents = list(yaml.safe_load_all(Path(path).read_text(encoding="utf-8")))
    deployments = [document for document in documents if document and document.get("kind") == "Deployment"]
    prefixes = []
    run_to_service = {}
    for deployment in deployments:
        metadata = deployment.get("metadata", {})
        name = metadata["name"]
        app = metadata.get("labels", {}).get("app")
        service = name[len(app) + 1:] if app and name.startswith(app + "-") else name
        prefixes.append((service, name))
        run_to_service[metadata.get("labels", {}).get("run", name)] = service

    service_selectors = {}
    entry_services = set()
    for document in documents:
        if not document or document.get("kind") != "Service":
            continue
        spec = document.get("spec", {})
        service_name = document.get("metadata", {}).get("name")
        run = spec.get("selector", {}).get("run")
        if service_name and run:
            service_selectors[service_name] = run
        if spec.get("type") in {"NodePort", "LoadBalancer"} and run in run_to_service:
            entry_services.add(run_to_service[run])

    unresolved_backends = set()
    for document in documents:
        if not document or document.get("kind") != "Ingress":
            continue
        spec = document.get("spec", {})
        backends = [spec.get("defaultBackend", {})]
        for rule in spec.get("rules", []):
            for http_path in rule.get("http", {}).get("paths", []):
                backends.append(http_path.get("backend", {}))
        for backend in backends:
            service_name = backend.get("service", {}).get("name")
            if not service_name:
                continue
            run = service_selectors.get(service_name, service_name)
            if run in run_to_service:
                entry_services.add(run_to_service[run])
            else:
                unresolved_backends.add(service_name)

    if not entry_services:
        details = f"; unresolved Ingress backends: {sorted(unresolved_backends)}" if unresolved_backends else ""
        raise ValueError(f"No entry service found via NodePort, LoadBalancer or Ingress{details}")
    return {
        "services": prefixes,
        "entry_services": entry_services,
        "all_services": sorted(run_to_service.values()),
    }


def apply_deployment(df, rules):
    prefixes = rules["services"]

    def service_for(hostname):
        for service, prefix in prefixes:
            if hostname.startswith(prefix):
                return service
        return "unknown"

    df["service"] = df["hostname"].map(service_for)
    df["kind"] = "internal"
    entrypoint = df["service"].isin(rules["entry_services"]) & (df["eoi"] == 0) & (df["ess"] == 0)
    df.loc[entrypoint, "kind"] = "entrypoint"
    df["operation_short"] = df["operation"].map(short_operation)
    return df


def infer_rpc_roles(df):
    parents = df["parent_index"].to_numpy()
    services = df["service"].to_numpy()
    kinds = df["kind"].to_numpy(dtype=object)
    for child, parent in enumerate(parents):
        if parent < 0 or services[parent] == services[child]:
            continue
        if kinds[child] == "internal":
            kinds[child] = "server"
        if kinds[parent] == "internal":
            kinds[parent] = "client"
    df["kind"] = kinds
    return df


def build_tree(df, clock_skew_tolerance_ns=0):
    df = df.sort_values(["trace_id", "eoi", "tin_ns"], kind="stable").reset_index(drop=True)
    trace_ids = df["trace_id"].to_numpy()
    tin = df["tin_ns"].to_numpy()
    tout = df["tout_ns"].to_numpy()
    ess = df["ess"].to_numpy()
    services = df["service"].to_numpy()
    parents = np.full(len(df), -1, dtype=np.int64)
    stack = []

    for i in range(len(df)):
        if i == 0 or trace_ids[i] != trace_ids[i - 1] or ess[i] == 0:
            stack = []
        depth = ess[i]
        while stack and ess[stack[-1]] >= depth:
            stack.pop()
        if stack and ess[stack[-1]] == depth - 1:
            parent = stack[-1]
            tolerance = clock_skew_tolerance_ns if services[parent] != services[i] else 0
            if tin[parent] - tolerance <= tin[i] and tout[i] <= tout[parent] + tolerance:
                parents[i] = parent
        stack.append(i)

    df["parent_index"] = parents
    children = [[] for _ in range(len(df))]
    for child, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(child)
    return df, children


def covered_duration(intervals, start, end):
    clipped = [
        (max(start, interval_start), min(end, interval_end))
        for interval_start, interval_end in intervals
        if min(end, interval_end) > max(start, interval_start)
    ]
    if not clipped:
        return 0
    clipped.sort()
    covered = 0
    current_start, current_end = clipped[0]
    for next_start, next_end in clipped[1:]:
        if next_start > current_end:
            covered += current_end - current_start
            current_start, current_end = next_start, next_end
        else:
            current_end = max(current_end, next_end)
    return covered + current_end - current_start


def add_rpc_metrics(df, children):
    kind = df["kind"].to_numpy()
    service = df["service"].to_numpy()
    tin = df["tin_ns"].to_numpy()
    tout = df["tout_ns"].to_numpy()
    duration = df["duration_ns"].to_numpy()
    parents = df["parent_index"].to_numpy()
    rpc_parent = np.full(len(df), -1, dtype=np.int64)

    for child in np.flatnonzero(kind == "server"):
        parent = parents[child]
        if parent >= 0 and kind[parent] == "client" and service[parent] != service[child]:
            rpc_parent[child] = parent

    local_service_ns = np.full(len(df), np.nan)
    for endpoint in np.flatnonzero((kind == "entrypoint") | (kind == "server")):
        intervals = []
        stack = list(children[endpoint])
        while stack:
            child = stack.pop()
            has_rpc_child = np.any(rpc_parent[children[child]] == child) if children[child] else False
            if kind[child] == "client" and has_rpc_child:
                intervals.append((tin[child], tout[child]))
                continue
            stack.extend(children[child])
        local_service_ns[endpoint] = duration[endpoint] - covered_duration(intervals, tin[endpoint], tout[endpoint])

    df["local_service_ns"] = local_service_ns
    return rpc_parent


def iso_utc(timestamp_ns):
    return datetime.fromtimestamp(timestamp_ns / 1e9, tz=timezone.utc).isoformat()


def prepare_samples(df, rpc_parent, root_rule, first_root_tin, warmup_seconds, initial_root_count):
    roots = df.loc[
        (df["kind"] == "entrypoint")
        & (df["eoi"] == root_rule.get("eoi", 0))
        & (df["ess"] == root_rule.get("ess", 0))
    ].copy().sort_values("tin_ns")
    roots["entrypoint"] = roots["operation_short"]
    roots["timestamp_utc"] = roots["tin_ns"].map(iso_utc)
    roots["relative_time_s"] = (roots["tin_ns"] - first_root_tin) / 1e9
    roots["response_ms"] = roots["duration_ns"] / 1e6
    roots["webui_local_ms"] = roots["local_service_ns"] / 1e6
    roots = roots.loc[
        (roots["relative_time_s"] >= warmup_seconds)
        & (roots["response_ms"] > roots["webui_local_ms"])
    ].copy()

    edge_records = []
    for child in np.flatnonzero(rpc_parent >= 0):
        parent = rpc_parent[child]
        edge_records.append({
            "trace_id": df.at[child, "trace_id"],
            "caller_service": df.at[parent, "service"],
            "callee_service": df.at[child, "service"],
            "callee_operation": df.at[child, "operation_short"],
            "rpc_overhead_ms": (df.at[parent, "duration_ns"] - df.at[child, "duration_ns"]) / 1e6,
        })
    rpc = pd.DataFrame(edge_records)
    trace_ids = set(roots["trace_id"])
    rpc = rpc.loc[rpc["trace_id"].isin(trace_ids)].copy()
    service_samples = df.loc[
        df["trace_id"].isin(trace_ids)
        & ((df["kind"] == "entrypoint") | (df["kind"] == "server"))
        & df["local_service_ns"].notna(),
        ["trace_id", "service", "hostname", "tin_ns", "tout_ns", "local_service_ns"],
    ].copy()
    service_samples["local_service_ms"] = service_samples["local_service_ns"] / 1e6
    return roots, rpc, service_samples, initial_root_count - len(roots)


def call_statistics(rpc, roots):
    rows = []
    for (caller, callee), pair in rpc.groupby(["caller_service", "callee_service"]):
        counts = pair.groupby("trace_id").size().reindex(roots["trace_id"], fill_value=0)
        rows.append({
            "caller": caller,
            "callee": callee,
            "observed_mean": float(counts.mean()),
            "observed_median": float(counts.median()),
            "observed_p95": float(counts.quantile(0.95)),
            "modelled_calls": int(round(counts.median())),
        })
    return rows


def generate_call_graph(arrivals, rpc, scenarios_by_trace, unknown, source_name, warmup_seconds, excluded):
    data = arrivals.copy()
    data["scenario"] = data["trace_id"].map(scenarios_by_trace)
    scenarios = []
    for name, roots in data.groupby("scenario", sort=True):
        scenario_rpc = rpc.loc[rpc["trace_id"].isin(set(roots["trace_id"]))]
        scenarios.append({"name": name, "calls": call_statistics(scenario_rpc, roots)})
    return {
        "schema_version": 1,
        "source_dataset": source_name,
        "warmup_seconds": warmup_seconds,
        "excluded_before_classification": excluded,
        "unclassified_requests": len(unknown),
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }


def observed_max_concurrency(intervals):
    events = []
    for start, end in intervals:
        if end > start:
            events.append((int(start), 1))
            events.append((int(end), -1))
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    maximum = 0
    for _, delta in events:
        active += delta
        maximum = max(maximum, active)
    return maximum


def concurrency_summary(group):
    per_pod = {}
    for hostname, pod_samples in group.groupby("hostname"):
        per_pod[str(hostname)] = observed_max_concurrency(
            zip(pod_samples["tin_ns"], pod_samples["tout_ns"])
        )
    return {
        "method": "maximum overlapping inclusive endpoint intervals per pod",
        "sample_count": len(group),
        "observed_max_active_requests": max(per_pod.values(), default=0),
        "per_pod_max": per_pod,
    }


def fit_distribution(samples, seed, kind):
    if kind == "lognorm":
        distribution = fit_lognorm(samples)
        distribution["args"]["seed"] = seed
        return distribution
    return fit_quantile_mixture(samples, seed)


def generate_service_times(service_samples, seed, required_services=None, distribution_kind="quantile-mixture"):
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
        distribution = fit_distribution(samples, seed + index, distribution_kind)
        concurrency = concurrency_summary(group)
        result[service] = {
            "mec": distribution,
            "cloud": distribution,
            "max_processes": max(1, concurrency["observed_max_active_requests"]),
            "concurrency": concurrency,
            "fit": fit_diagnostics(samples, distribution),
        }
    return result


def response_stats(roots):
    return {
        "mean_ms": float(roots["response_ms"].mean()),
        "p50_ms": float(roots["response_ms"].median()),
        "p95_ms": float(roots["response_ms"].quantile(0.95)),
        "p99_ms": float(roots["response_ms"].quantile(0.99)),
    }


def generate_workload(arrivals, scenarios_by_trace, source_name, warmup_seconds, excluded):
    data = arrivals.copy()
    data["scenario"] = data["trace_id"].map(scenarios_by_trace)
    data = data.dropna(subset=["scenario"])
    data["timestamp_unix"] = unix_timestamps(data["timestamp_utc"])
    data = data.sort_values("timestamp_unix")
    names = sorted(data["scenario"].unique())
    workflow_ids = {name: index for index, name in enumerate(names, start=1)}
    observation_seconds = float(data["relative_time_s"].iloc[-1] - data["relative_time_s"].iloc[0])
    scenarios = []
    for name, roots in data.groupby("scenario", sort=True):
        duration = float(roots["relative_time_s"].max() - roots["relative_time_s"].min())
        scenarios.append({
            "workflow_id": workflow_ids[name],
            "name": name,
            "request_count": len(roots),
            "observed_request_rate_per_s": (len(roots) - 1) / duration if duration > 0 else 0.0,
            "response": response_stats(roots),
        })
    metadata = {
        "schema_version": 1,
        "source_dataset": source_name,
        "warmup_seconds": warmup_seconds,
        "excluded_requests": excluded,
        "request_count": len(data),
        "observed_request_rate_per_s": (len(data) - 1) / observation_seconds,
        "start_time_unix": float(data["timestamp_unix"].iloc[0]),
        "duration_seconds": observation_seconds + float(data["response_ms"].max()) / 1000 + 20,
        "workflow_ids": workflow_ids,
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


def main():
    parser = argparse.ArgumentParser(description="Generate model artifacts from universal Kieker CSV")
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
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if bool(args.trace_rules) == bool(args.deployment):
        raise ValueError("Specify exactly one of --trace-rules or --deployment")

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
    initial_root_count = len(all_roots)
    first_root_tin = int(args.start_time_unix * 1e9) if args.start_time_unix is not None else int(all_roots["tin_ns"].min())
    if args.end_time_unix is not None and args.end_time_unix * 1e9 <= first_root_tin:
        raise ValueError("end-time-unix must be greater than start-time-unix")
    warmup_roots = all_roots.loc[all_roots["tin_ns"] >= first_root_tin + args.warmup_seconds * 1e9]
    if args.end_time_unix is not None:
        warmup_roots = warmup_roots.loc[warmup_roots["tin_ns"] <= args.end_time_unix * 1e9]
    df = df.loc[df["trace_id"].isin(set(warmup_roots["trace_id"]))].copy()

    if args.clock_skew_tolerance_ms < 0:
        raise ValueError("clock-skew-tolerance-ms must be non-negative")
    df, children = build_tree(df, int(args.clock_skew_tolerance_ms * 1e6))
    if auto_mode:
        df = infer_rpc_roles(df)
    rpc_parent = add_rpc_metrics(df, children)
    arrivals, rpc, service_samples, excluded = prepare_samples(
        df, rpc_parent, root_rule, first_root_tin, args.warmup_seconds, initial_root_count
    )
    scenario_rules = load_scenario_rules(args.scenario_rules)
    scenarios_by_trace, unknown = assign_scenarios(arrivals, rpc, scenario_rules)
    source_name = args.input.name
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_json(args.output_dir / "call_graph.json", generate_call_graph(
        arrivals, rpc, scenarios_by_trace, unknown, source_name, args.warmup_seconds, excluded
    ))
    overhead = rpc["rpc_overhead_ms"]
    one_way_samples = overhead / args.one_way_divisor
    network_distribution = fit_distribution(one_way_samples, args.seed + 1, args.distribution)
    write_json(args.output_dir / "network_model.json", {
        "schema_version": 1,
        "source_dataset": source_name,
        "warmup_seconds": args.warmup_seconds,
        "sample_count": len(overhead),
        "kind": "effective RPC overhead, not independently measured RTT",
        "one_way": {
            "method": f"rpc_overhead_ms / {args.one_way_divisor:g}",
            **network_distribution,
            "fit": fit_diagnostics(one_way_samples, network_distribution),
        },
    })
    write_json(args.output_dir / "service_times.json", generate_service_times(
        service_samples, args.seed, required_services, args.distribution
    ))
    workload, replay = generate_workload(arrivals, scenarios_by_trace, source_name, args.warmup_seconds, excluded)
    write_json(args.output_dir / "workload.json", workload)
    replay.to_csv(args.output_dir / "all-scenarios.csv", index=False, float_format="%.9f")
    print(f"Generated {workload['request_count']} requests and {len(workload['workflow_ids'])} workflows in {args.output_dir}")


if __name__ == "__main__":
    main()
