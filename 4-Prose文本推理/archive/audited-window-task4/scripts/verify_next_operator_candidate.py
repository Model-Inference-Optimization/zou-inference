#!/usr/bin/env python3
"""Validate a prepared operator candidate; --run explicitly performs activation and functional smoke."""
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import re

ROOT = Path("/home/zoujiarui/aiinfra/task4")


def helper(name):
    spec = importlib.util.spec_from_file_location("next_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    exec(compile(Path(spec.origin).read_text(), spec.origin, "exec"), module.__dict__)
    return module


def validate_prepared(config_path, root=ROOT):
    p = helper("prepare_next_operator_candidate")
    root = Path(root).resolve()
    path = p.inside(config_path, root / "configs")
    cfg = p.read(path)
    run = cfg.get("id", "")
    if not re.fullmatch(r"candidate-next-operators-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}", run) or path.name != run + ".json":
        raise ValueError("Prepared candidate identity mismatch")
    generation = cfg.get("environment", {}).get("TASK4_LAUNCH_GENERATION", "")
    if not re.fullmatch(r"[0-9a-f]{32}", generation) or not run.endswith(generation[:12]):
        raise ValueError("Prepared generation mismatch")
    prov = cfg["provenance"]
    base_path = p.inside(root / prov["source_config"], root / "configs")
    if p.digest(base_path) != prov["source_sha256"]:
        raise ValueError("Base config drift")
    base, frozen_sources, chain = p.frozen_base(base_path, root)
    selection = prov["selection"]
    if selection.get("attention") not in ("native_load", "parallel_footer") or not isinstance(selection.get("packet_vector"), bool) or not isinstance(selection.get("fc2_metadata"), bool):
        raise ValueError("Unexpected operator selection")
    attention_gate = selection["attention_gate"] if selection["attention"] == "parallel_footer" else None
    packet_gate = selection.get("packet_gate") if selection["packet_vector"] else None
    fc2_gate = selection.get("fc2_gate") if selection["fc2_metadata"] else None
    if not attention_gate and not packet_gate and not fc2_gate:
        raise ValueError("No selected operator change")
    actual, selected_sources, trees = p.selection_evidence(base, attention_gate, packet_gate, root, fc2_gate)
    frozen_sources.update(selected_sources)
    expected_provenance = dict(schema=1, source_config=str(base_path.relative_to(root)),
        source_sha256=p.digest(base_path), frozen_config_chain=chain, selection=actual,
        sources=frozen_sources, package_trees=trees, status="prepared-not-launched",
        model_correctness="pending", formal_performance_gain=None)
    if prov != expected_provenance:
        raise ValueError("Prepared source, evidence or package-tree closure drift")
    expected = p.expected_config(base, run, generation, cfg["created_utc"], actual, root)
    expected["provenance"] = expected_provenance
    if cfg != expected:
        raise ValueError("Unexpected environment, argv or metadata delta")
    return cfg


def context(run, root=ROOT):
    p = helper("prepare_next_operator_candidate")
    v = helper("verify_workload_candidate")
    root = Path(root).resolve()
    cfg = validate_prepared(root / "configs" / (run + ".json"), root)
    out = root / "results" / run
    launch = p.read(out / "launch.json")
    if p.read(out / "effective-config.json") != cfg:
        raise ValueError("Prepared/effective configuration drift")
    expected_launch = {"id": run, "gpu_ids": [4, 5, 6, 7], "config": "configs/" + run + ".json",
        "config_sha256": p.digest(root / "configs" / (run + ".json")),
        "log": str(out / "service.log"), "effective_config": str(out / "effective-config.json"),
        "phase_run_dir": None}
    if any(launch.get(k) != value for k, value in expected_launch.items()) or int(launch.get("pid", 0)) <= 0:
        raise ValueError("Launch identity, source hash, GPU or path mismatch")
    normalized = copy.deepcopy(cfg)
    normalized["id"] = v._launcher.SUPPORTED_TEMPLATES[v.COMBINATION_TEMPLATE]
    v._launcher.validate_template(normalized, root, v.COMBINATION_TEMPLATE)
    generation = cfg["environment"]["TASK4_LAUNCH_GENERATION"]
    return dict(root=root, out=out, launch=launch, config=cfg, generation=generation,
        snapshot_dir=out / "workload-snapshots" / generation,
        template_name=v.COMBINATION_TEMPLATE, expected_source_pins=None)


def records(lines, marker):
    return [json.loads(line.split(marker, 1)[1]) for line in lines if marker in line]


def rank_records(rows, label):
    if len(rows) != 4 or {r.get("data_parallel_rank") for r in rows} != {0, 1, 2, 3}:
        raise ValueError("Expected four exact worker activation records: " + label)
    if len({r.get("pid") for r in rows}) != 4:
        raise ValueError("Worker PIDs are not distinct: " + label)


def rpc_row(v, method, expected_pid=None, require_rank=True):
    envelope = v.json_http("/collective_rpc", {"method": method, "timeout": 30}, timeout=40)["data"]
    rows = envelope.get("results", envelope) if isinstance(envelope, dict) else envelope
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Expected one worker from default DP0 EngineCore RPC: " + method)
    row = rows[0]
    if require_rank and row.get("data_parallel_rank") != 0:
        raise ValueError("Default RPC did not reach DP0: " + method)
    if expected_pid is not None and row.get("pid") != expected_pid:
        raise ValueError("RPC PID differs from DP0 activation: " + method)
    return row


def validate_attention(row, selection, generation, compiled=False):
    if (row.get("active") is not True or row.get("generation") != generation
            or row.get("module_name") != selection["attention_module"]
            or row.get("candidate_sha256") != selection["attention_candidate_sha256"]
            or row.get("gate") != selection["attention_gate"]
            or row.get("gate_sha256") != selection["attention_gate_sha256"]):
        raise ValueError("Attention activation identity/source mismatch")
    if not row.get("factory_modules"):
        raise ValueError("Attention factory was not rebound")
    if compiled and (row.get("stats", {}).get("factory_calls", 0) <= 0 or row.get("module_loaded") is not True):
        raise ValueError("Attention factory did not compile/load")


def validate_fc1(row, cfg, compiled=False):
    p = helper("prepare_next_operator_candidate")
    path = Path(cfg["cwd"]) / "runtime/patches/task4_fc1_schedule"
    manifest = p.read(path / "manifest.json")
    expected = dict(active=True, variant="paired_compact_a",
        source_sha256=manifest["variants"]["paired_compact_a.py"], parent_sha256=manifest["source_sha256"],
        helper_sha256=manifest["helper_sha256"], integration_sha256=p.digest(path / "integration.py"),
        extension_sha256=p.digest(path / "extension.py"), gate=cfg["environment"]["TASK4_FC1_SCHEDULE_GATE"],
        gate_sha256=p.digest(cfg["environment"]["TASK4_FC1_SCHEDULE_GATE"]),
        generation=cfg["environment"]["TASK4_LAUNCH_GENERATION"])
    if any(row.get(k) != value for k, value in expected.items()):
        raise ValueError("FC1 activation identity/source mismatch")
    if not row.get("factory_modules") or not row.get("compiler_modules"):
        raise ValueError("FC1 factory/compiler was not rebound")
    if compiled and row.get("stats", {}).get("compile_calls", 0) <= 0:
        raise ValueError("FC1 overlay not compiled")


def validate_packet(row, selection, generation):
    if not selection["packet_vector"]:
        if row.get("active") is not False:
            raise ValueError("Unselected packet vector overlay is active")
        return
    expected = dict(active=True, generation=generation, gate=selection["packet_gate"],
        gate_sha256=selection["packet_gate_sha256"], sources=selection["packet_sources"],
        packet_layout_changed=False, collective_protocol_changed=False, event_protocol_changed=False,
        captured_graphs_hot_switch_supported=False)
    if any(row.get(k) != value for k, value in expected.items()):
        raise ValueError("Packet activation identity/source mismatch")



def validate_fc2(row, selection, generation, compiled=False):
    if not selection["fc2_metadata"]:
        if row.get("active") is not False:
            raise ValueError("Unselected FC2 overlay is active")
        return
    expected = dict(active=True, generation=generation, gate=selection["fc2_gate"],
        gate_sha256=selection["fc2_gate_sha256"], manifest_sha256=selection["fc2_manifest_sha256"],
        candidate_manifest_sha256=selection["fc2_candidate_manifest_sha256"],
        compile_closure_digest=selection["fc2_compile_closure_digest"], captured_graph_hot_switch=False)
    if any(row.get(k) != value for k, value in expected.items()):
        raise ValueError("FC2 activation identity/source mismatch")
    if not row.get("factory_modules") or not row.get("compiler_modules"):
        raise ValueError("FC2 factory/compiler was not rebound")
    if compiled and (row.get("stats", {}).get("compile_calls", 0) <= 0
                     or row.get("stats", {}).get("factory_candidate_calls", 0) <= 0
                     or row.get("parent_fc1_stats", {}).get("compile_calls", 0) <= 0):
        raise ValueError("Combined FC1 and FC2 overlays did not compile")


def live_features(pid, c, root_process=False):
    cfg = c["config"]
    proc = Path("/proc") / str(pid)
    environment = dict(item.split(b"=", 1) for item in (proc / "environ").read_bytes().split(b"\0") if b"=" in item)
    keys = ("TASK4_ATTENTION_NATIVE_LOAD", "TASK4_ATTENTION_NATIVE_GATE",
            "TASK4_ATTENTION_PARALLEL_FOOTER", "TASK4_ATTENTION_PARALLEL_GATE",
            "TASK4_PACKET_VECTOR", "TASK4_PACKET_VECTOR_GATE", "TASK4_FC2_METADATA",
            "TASK4_FC2_METADATA_GATE", "TASK4_INDEXER_CALL_CAP",
            "TASK4_INDEXER_RAGGED", "TASK4_INDEXER_RAGGED_MIN_ROWS",
            "TASK4_FC1_SCHEDULE_VARIANT", "TASK4_FC1_SCHEDULE_GATE", "TASK3_WORKER_EXTENSION_CLS")
    for key in keys:
        expected = cfg["environment"].get(key)
        actual = environment.get(key.encode())
        if actual != (None if expected is None else expected.encode()):
            raise ValueError("Live process operator environment mismatch: " + key)
    if root_process:
        command = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if command != [value.encode() for value in cfg["argv"]]:
            raise ValueError("Live root argv differs from exact prepared engine command")


def activation(c):
    p = helper("prepare_next_operator_candidate")
    v = helper("verify_workload_candidate")
    v.live_process(c["launch"]["pid"], c)
    live_features(c["launch"]["pid"], c, root_process=True)
    cfg = c["config"]
    selection = cfg["provenance"]["selection"]
    lines = Path(cfg["log"]).read_text(errors="replace").splitlines()
    operators = records(lines, "[task4-operator-next] ")
    caps = records(lines, "[task4-indexer-call-cap] ")
    fc1 = records(lines, "[task4-fc1-schedule] ")
    # FC1 prints its own marker only through its old extension. The next worker
    # calls integration.install directly; its exact state is in operator marker.
    if fc1:
        raise ValueError("Unexpected nested FC1 worker hook activation")
    rank_records(operators, "operators")
    rank_records(caps, "indexer cap")
    if sum("[task3-k4-packet] " in line for line in lines) != 4:
        raise ValueError("Missing four retained K4 packet hooks")
    pins = p.read(c["root"] / "runtime/patches/task4_indexer_call_cap/source-pins.json")
    for operator in operators:
        rank = operator["data_parallel_rank"]
        cap = next(r for r in caps if r["data_parallel_rank"] == rank)
        if operator["pid"] != cap["pid"] or operator.get("generation") != c["generation"]:
            raise ValueError("Operator/cap worker identity mismatch")
        v.live_process(operator["pid"], c)
        live_features(operator["pid"], c)
        if (cap.get("active") is not True or cap.get("existing_parent_hook_completed") is not True
                or cap.get("launch_generation") != c["generation"] or cap.get("profiling_logits_mb") != 512
                or cap.get("source_pins") != pins or cap.get("installer", {}).get("cap_bytes") != 268435456
                or cap.get("installer", {}).get("active") is not True):
            raise ValueError("Retained cap/parent hook incomplete")
        validate_attention(operator["attention"], selection, c["generation"])
        validate_fc1(operator["fc1"], cfg)
        validate_fc2(operator.get("fc2", {"active": False}), selection, c["generation"])
        indexer = operator.get("indexer", {})
        if indexer.get("active") is not True or indexer.get("generation") != c["generation"] or indexer.get("min_rows") != 384:
            raise ValueError("Retained ragged indexer hook incomplete")
        validate_packet(operator["packet"], selection, c["generation"])
    dp0 = next(r for r in operators if r["data_parallel_rank"] == 0)
    pid = dp0["pid"]
    cap = rpc_row(v, "task4_indexer_call_cap_status", pid)
    if cap != next(r for r in caps if r["data_parallel_rank"] == 0):
        raise ValueError("Cap RPC differs from activation marker")
    attention = rpc_row(v, "task4_attention_native_status", pid)
    fc1_live = rpc_row(v, "task4_fc1_schedule_status", pid)
    fc2_live = rpc_row(v, "task4_fc2_metadata_status", pid, require_rank=False)
    packet = rpc_row(v, "task4_packet_vector_status", pid, require_rank=False)
    indexer = rpc_row(v, "task4_indexer_ragged_status", pid, require_rank=False)
    validate_attention(attention, selection, c["generation"], compiled=True)
    validate_fc1(fc1_live, cfg, compiled=True)
    validate_fc2(fc2_live, selection, c["generation"], compiled=True)
    validate_packet(packet, selection, c["generation"])
    if indexer.get("active") is not True or not isinstance(indexer.get("stats"), list) or not indexer["stats"]:
        raise ValueError("Ragged indexer RPC has no active wrappers")
    snapshots = v.snapshots(c)
    if not v.validate_clear(snapshots):
        raise ValueError("Activation requires an idle selected service")
    result = dict(run=cfg["id"], generation=c["generation"], workers=operators, cap_workers=caps,
        dp0_rpc=dict(cap=cap, attention=attention, fc1=fc1_live, fc2=fc2_live, packet=packet, indexer=indexer),
        scheduler_clear=True, default_rpc_worker_count=1, source_hashes_verified=True, performance_claim=None)
    (c["out"] / "next-operator-activation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", help="Prepared config basename, path, or run id")
    parser.add_argument("--run", action="store_true", help="Explicit live activation plus functional smoke")
    args = parser.parse_args(argv)
    path = Path(args.candidate)
    if not path.is_absolute():
        path = ROOT / "configs" / (path.name if path.suffix == ".json" else path.name + ".json")
    cfg = validate_prepared(path)
    if not args.run:
        print(json.dumps(dict(prepared_valid=True, run=cfg["id"], live_execution=False, performance_claim=None), indent=2))
        return 0
    c = context(cfg["id"])
    active = activation(c)
    v = helper("verify_workload_candidate")
    plan = v.build_plan(c)
    plan["template"] = "candidate-next-operators"
    report, out = v.execute(c, plan)
    try:
        live = rpc_row(v, "task4_indexer_ragged_status", active["dp0_rpc"]["cap"]["pid"], require_rank=False)
        before = sum(r.get("fast_calls", 0) for r in active["dp0_rpc"]["indexer"]["stats"])
        after = sum(r.get("fast_calls", 0) for r in live.get("stats", []))
        report["ragged_indexer_after_smoke"] = live
        report["ragged_indexer_fast_calls_before"] = before
        report["ragged_indexer_fast_calls_after"] = after
        report["checks"]["ragged_indexer_fast_calls_increased"] = live.get("active") is True and after > before
    except Exception as exc:
        report["checks"]["ragged_indexer_fast_calls_increased"] = False
        report["ragged_indexer_error"] = dict(type=type(exc).__name__, message=str(exc))
    report["passed"] = report.get("passed") is True and all(report["checks"].values())
    report["performance_claim"] = None
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=report["passed"], activation=str(c["out"] / "next-operator-activation.json"),
        report=str(out / "report.json"), checks=report["checks"], performance_claim=None), indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
