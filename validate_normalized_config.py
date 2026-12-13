import argparse
import json
import math
from pathlib import Path

import pandas as pd


class Validation:
    def __init__(self):
        self.violations = []
        self.check_count = 0

    def check(self, condition, rule_id, path, expected, actual):
        self.check_count += 1
        if not condition:
            self.violations.append({
                "rule_id": rule_id,
                "path": path,
                "expected": expected,
                "actual": actual,
            })

    def report(self):
        return {
            "status": "FAIL" if self.violations else "PASS",
            "summary": {
                "checks": self.check_count,
                "errors": len(self.violations),
            },
            "violations": self.violations,
        }


def load_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def positive(value):
    return finite(value) and value > 0


def non_negative(value):
    return finite(value) and value >= 0


def normalized_distribution_name(value):
    return value.replace("_", "") if isinstance(value, str) else value


def canonical_service_name(name, known_names):
    if name in known_names:
        return name
    matches = [known for known in known_names if name.endswith("-" + known)]
    return matches[0] if len(matches) == 1 else name


def check_distribution(validation, distribution, path):
    validation.check(isinstance(distribution, dict), "DIST-001", path, "Distribution object", distribution)
    if not isinstance(distribution, dict):
        return
    args = distribution.get("args", {})
    if distribution.get("distribution") == "mixture":
        validation.check(isinstance(args, list) and bool(args), "DIST-007", f"{path}.args", "Non-empty component list", args)
        if not isinstance(args, list):
            return
        weights = []
        for index, component in enumerate(args):
            weight = component.get("weight")
            weights.append(weight if finite(weight) else 0)
            validation.check(finite(weight) and weight > 0, "DIST-008", f"{path}.args[{index}].weight", "Positive finite weight", weight)
            check_distribution(validation, component, f"{path}.args[{index}]")
        validation.check(math.isclose(sum(weights), 1.0, abs_tol=1e-9), "DIST-009", f"{path}.args weights", 1.0, sum(weights))
        return
    validation.check(isinstance(args, dict), "DIST-002", f"{path}.args", "Arguments object", args)
    for key, value in args.items():
        if key == "seed":
            validation.check(isinstance(value, int) and not isinstance(value, bool), "DIST-003", f"{path}.args.seed", "Integer", value)
        else:
            validation.check(finite(value), "DIST-004", f"{path}.args.{key}", "Finite number", value)
    if "sigma" in args:
        validation.check(args["sigma"] > 0, "DIST-005", f"{path}.args.sigma", "> 0", args["sigma"])
    if "sd" in args:
        validation.check(args["sd"] >= 0, "DIST-006", f"{path}.args.sd", ">= 0", args["sd"])


def check_services(validation, config):
    services = config.get("services", {})
    microservices = config.get("microservice_types", {})
    replica_sets = config.get("replica_sets", {})
    service_names = set(services)
    microservice_names = set(microservices)

    validation.check(service_names == microservice_names, "SVC-001", "services/microservice_types", sorted(service_names), sorted(microservice_names))
    for name, definition in services.items():
        validation.check(definition.get("selector") == name, "SVC-002", f"services.{name}.selector", name, definition.get("selector"))

    replica_selectors = set()
    for name, replica_set in replica_sets.items():
        path = f"replica_sets.{name}"
        selector = replica_set.get("selector")
        replicas = replica_set.get("replicas")
        replica_selectors.add(selector)
        validation.check(selector in service_names, "REPL-001", f"{path}.selector", "Existing service", selector)
        validation.check(selector in microservice_names, "REPL-002", f"{path}.selector", "Existing microservice type", selector)
        validation.check(isinstance(replicas, int) and not isinstance(replicas, bool) and replicas > 0, "REPL-003", f"{path}.replicas", "Positive integer", replicas)
        validation.check(replica_set.get("name") == name, "REPL-004", f"{path}.name", name, replica_set.get("name"))
    validation.check(replica_selectors == service_names, "REPL-005", "replica_sets selectors", sorted(service_names), sorted(replica_selectors))
    return service_names


def check_times(validation, config, workload, replay):
    start_time = config.get("start_time")
    duration = config.get("duration")
    warmup = config.get("warmup_duration")
    cooldown = config.get("cooldown_duration")
    expected_start = workload["start_time_unix"]
    expected_duration = workload["duration_seconds"]

    validation.check(finite(start_time), "TIME-001", "start_time", "Finite timestamp", start_time)
    validation.check(math.isclose(start_time, expected_start, abs_tol=1e-6), "TIME-002", "start_time", expected_start, start_time)
    validation.check(math.isclose(start_time, float(replay["Generation.Time"].iloc[0]), abs_tol=1e-6), "TIME-003", "start_time", float(replay["Generation.Time"].iloc[0]), start_time)
    validation.check(positive(duration), "TIME-004", "duration", "> 0", duration)
    validation.check(math.isclose(duration, expected_duration, abs_tol=1e-6), "TIME-005", "duration", expected_duration, duration)
    validation.check(non_negative(warmup), "TIME-006", "warmup_duration", ">= 0", warmup)
    validation.check(non_negative(cooldown), "TIME-007", "cooldown_duration", ">= 0", cooldown)
    if finite(warmup) and finite(duration):
        validation.check(warmup < duration, "TIME-008", "warmup_duration", f"< duration ({duration})", warmup)
    validation.check(warmup == 0, "TIME-009", "warmup_duration", "0 for replay already filtered by warm-up", warmup)


def workflow_edges(steps):
    edges = set()

    def visit(items, parent=None):
        for step in items:
            if not isinstance(step, dict):
                continue
            name = step.get("name")
            if name:
                if parent:
                    edges.add((parent, name))
                next_parent = name
            else:
                next_parent = parent
            if step.get("type") == "parallel":
                for branch in step.get("branches", []):
                    visit([branch], next_parent)
            if "calls" in step:
                visit(step["calls"], next_parent)
            if "component_sequence" in step:
                visit(step["component_sequence"], next_parent)

    visit(steps)
    return edges


def check_workflows(validation, config, workload, call_graph, service_names):
    workflows = config.get("workflow_types", {})
    expected_ids = set(workload["workflow_ids"].values())
    actual_ids = {int(value) for value in workflows}
    validation.check(actual_ids == expected_ids, "WF-001", "workflow_types IDs", sorted(expected_ids), sorted(actual_ids))
    scenarios = {scenario["name"]: scenario for scenario in call_graph["scenarios"]}
    id_to_name = {value: key for key, value in workload["workflow_ids"].items()}
    trace_service_names = {
        service
        for scenario in scenarios.values()
        for call in scenario["calls"]
        for service in (call["caller"], call["callee"])
    }

    for workflow_id, workflow in workflows.items():
        numeric_id = int(workflow_id)
        scenario_name = id_to_name.get(numeric_id)
        path = f"workflow_types.{workflow_id}"
        validation.check(scenario_name is not None, "WF-002", path, "Known workflow ID", numeric_id)
        if scenario_name is None:
            continue
        steps = workflow.get("component_sequence", [])
        actual_edges = {
            (canonical_service_name(caller, trace_service_names), canonical_service_name(callee, trace_service_names))
            for caller, callee in workflow_edges(steps)
        }
        expected_edges = {(call["caller"], call["callee"]) for call in scenarios[scenario_name]["calls"]}
        validation.check(actual_edges == expected_edges, "WF-003", path, sorted(expected_edges), sorted(actual_edges))
        for step in steps:
            for caller, callee in workflow_edges([step]):
                validation.check(caller in service_names, "WF-004", f"{path}.caller", "Declared service", caller)
                validation.check(callee in service_names, "WF-005", f"{path}.callee", "Declared service", callee)


def check_numeric_parameters(validation, config, service_times, network_model):
    clusters = config.get("clusters", {})
    tiers = set()
    total_cpu = 0
    total_memory = 0
    for name, cluster in clusters.items():
        path = f"clusters.{name}"
        validation.check(isinstance(cluster.get("node_number"), int) and cluster["node_number"] > 0, "NUM-001", f"{path}.node_number", "Positive integer", cluster.get("node_number"))
        validation.check(positive(cluster.get("node_resources_cpu")), "NUM-002", f"{path}.node_resources_cpu", "> 0", cluster.get("node_resources_cpu"))
        validation.check(positive(cluster.get("node_resources_memory")), "NUM-003", f"{path}.node_resources_memory", "> 0", cluster.get("node_resources_memory"))
        tiers.add(cluster.get("tier"))
        if isinstance(cluster.get("node_number"), int) and cluster["node_number"] > 0:
            if positive(cluster.get("node_resources_cpu")):
                total_cpu += cluster["node_number"] * cluster["node_resources_cpu"]
            if positive(cluster.get("node_resources_memory")):
                total_memory += cluster["node_number"] * cluster["node_resources_memory"]

    required_cpu = 0
    required_memory = 0
    for name, service in config.get("microservice_types", {}).items():
        path = f"microservice_types.{name}"
        validation.check(positive(service.get("resources_requirements_cpu")), "NUM-004", f"{path}.resources_requirements_cpu", "> 0", service.get("resources_requirements_cpu"))
        validation.check(positive(service.get("resources_requirements_memory")), "NUM-005", f"{path}.resources_requirements_memory", "> 0", service.get("resources_requirements_memory"))
        validation.check(service.get("node_affinity") in tiers, "NUM-006", f"{path}.node_affinity", sorted(tiers), service.get("node_affinity"))
        actual_max_processes = service.get("max_processes")
        valid_max_processes = isinstance(actual_max_processes, int) and not isinstance(actual_max_processes, bool) and actual_max_processes > 0
        validation.check(valid_max_processes, "NUM-015", f"{path}.max_processes", "Required positive integer; KubeTwin otherwise defaults to 1", actual_max_processes)
        if positive(service.get("resources_requirements_cpu")):
            required_cpu += service["resources_requirements_cpu"]
        if positive(service.get("resources_requirements_memory")):
            required_memory += service["resources_requirements_memory"]

        artifact_name = canonical_service_name(name, set(service_times))
        expected_distribution = service_times.get(artifact_name)
        actual_distribution = service.get("service_time_distribution")
        has_trace_samples = expected_distribution is not None and expected_distribution.get("status") != "no_trace_samples"
        if valid_max_processes and has_trace_samples:
            expected_max_processes = expected_distribution.get("max_processes")
            validation.check(actual_max_processes == expected_max_processes, "NUM-016", f"{path}.max_processes", expected_max_processes, actual_max_processes)
        distributions_match = not has_trace_samples or (
            isinstance(actual_distribution, dict)
            and isinstance(expected_distribution, dict)
            and all(
                normalized_distribution_name(actual_distribution.get(location, {}).get("distribution"))
                == normalized_distribution_name(expected_distribution.get(location, {}).get("distribution"))
                and actual_distribution.get(location, {}).get("args") == expected_distribution.get(location, {}).get("args")
                for location in ("mec", "cloud")
            )
        )
        validation.check(distributions_match, "NUM-007", f"{path}.service_time_distribution", expected_distribution, actual_distribution)
        if isinstance(actual_distribution, dict):
            for location in ("mec", "cloud"):
                check_distribution(validation, actual_distribution.get(location), f"{path}.{location}")

    validation.check(required_cpu <= total_cpu, "NUM-008", "aggregate CPU requests", total_cpu, required_cpu)
    validation.check(required_memory <= total_memory, "NUM-009", "aggregate memory requests", total_memory, required_memory)

    latency_models = config.get("latency_models", [])
    location_count = len(clusters) + len(config.get("customers", {}))
    validation.check(len(latency_models) == location_count, "NUM-010", "latency_models rows", location_count, len(latency_models))
    for index, row in enumerate(latency_models):
        validation.check(len(row) == location_count - index, "NUM-011", f"latency_models[{index}]", location_count - index, len(row))
        for cell_index, distribution in enumerate(row):
            check_distribution(validation, distribution, f"latency_models[{index}][{cell_index}]")

    expected_matrix = network_model.get("latency_models") if network_model.get("schema_version", 1) >= 2 else None
    expected_external = network_model.get("external_client", {}).get("one_way", network_model["one_way"])
    expected_internal = network_model.get("internal_rpc", {}).get("one_way")

    def expected_latency(row_index, cell_index):
        if (
            isinstance(expected_matrix, list)
            and row_index < len(expected_matrix)
            and isinstance(expected_matrix[row_index], list)
            and cell_index < len(expected_matrix[row_index])
        ):
            return expected_matrix[row_index][cell_index]
        return expected_external if row_index == 0 else expected_internal

    if latency_models:
        for cell_index, actual_network in enumerate(latency_models[0][1:], start=1):
            expected_network = expected_latency(0, cell_index)
            if expected_network is None:
                continue
            validation.check(normalized_distribution_name(actual_network.get("distribution")) == normalized_distribution_name(expected_network["distribution"]), "NUM-012", f"user-cluster latency_models[0][{cell_index}]", expected_network["distribution"], actual_network.get("distribution"))
            validation.check(actual_network.get("args") == expected_network["args"], "NUM-013", f"user-cluster latency_models[0][{cell_index}].args", expected_network["args"], actual_network.get("args"))

    for row_index, row in enumerate(latency_models[1:], start=1):
        for cell_index, distribution in enumerate(row):
            expected_network = expected_latency(row_index, cell_index)
            if expected_network is None:
                continue
            expected = {
                "distribution": expected_network.get("distribution"),
                "args": expected_network.get("args"),
            }
            matches = (
                normalized_distribution_name(distribution.get("distribution"))
                == normalized_distribution_name(expected_network.get("distribution"))
                and distribution.get("args") == expected_network.get("args")
            )
            validation.check(matches, "NUM-014", f"internal latency_models[{row_index}][{cell_index}]", expected, distribution)


def check_replay(validation, config, workload, replay):
    filename = config.get("request_generation", {}).get("filename", "")
    validation.check(Path(filename).name == Path(workload["replay_file"]).name, "REPLAY-001", "request_generation.filename", Path(workload["replay_file"]).name, filename)
    validation.check(len(replay) == workload["request_count"], "REPLAY-002", "replay rows", workload["request_count"], len(replay))
    validation.check(replay["Generation.Time"].is_monotonic_increasing, "REPLAY-003", "Generation.Time", "Monotonic", "Non-monotonic")
    expected_ids = set(workload["workflow_ids"].values())
    validation.check(set(replay["Workflow.Type.ID"]) == expected_ids, "REPLAY-004", "Workflow.Type.ID", sorted(expected_ids), sorted(replay["Workflow.Type.ID"].unique()))
    expected_customers = {int(value) for value in config.get("customers", {})}
    actual_customers = {int(value) for value in replay["Customer.ID"].unique()}
    validation.check(actual_customers == expected_customers, "REPLAY-005", "Customer.ID", sorted(expected_customers), sorted(actual_customers))


def parse_args():
    parser = argparse.ArgumentParser(description="Validate normalized KubeTwin JSON configuration")
    parser.add_argument("--config", type=Path, default=Path("generated_normalized_config.json"))
    parser.add_argument("--call-graph", type=Path, default=Path("model_artifacts/call_graph.json"))
    parser.add_argument("--service-times", type=Path, default=Path("model_artifacts/service_times.json"))
    parser.add_argument("--network-model", type=Path, default=Path("model_artifacts/network_model.json"))
    parser.add_argument("--workload", type=Path, default=Path("model_artifacts/workload.json"))
    parser.add_argument("--replay-csv", type=Path, default=Path("model_artifacts/all-scenarios.csv"))
    parser.add_argument("--report", type=Path, default=Path("normalized_validation_report.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_json(args.config)
    call_graph = load_json(args.call_graph)
    service_times = load_json(args.service_times)
    network_model = load_json(args.network_model)
    workload = load_json(args.workload)
    replay = pd.read_csv(args.replay_csv)

    validation = Validation()
    service_names = check_services(validation, config)
    check_times(validation, config, workload, replay)
    check_workflows(validation, config, workload, call_graph, service_names)
    check_numeric_parameters(validation, config, service_times, network_model)
    check_replay(validation, config, workload, replay)

    report = validation.report()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{report['status']}: {report['summary']['errors']} errors; report: {args.report}")
    raise SystemExit(1 if report["status"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
