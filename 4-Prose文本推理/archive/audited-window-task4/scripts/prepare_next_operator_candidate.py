#!/usr/bin/env python3
"""Prepare an inactive, source-gated operator candidate. Never launches or probes CUDA."""
from pathlib import Path
import argparse
import ast
import copy
import datetime
import hashlib
import importlib.util
import json
import re
import uuid

ROOT = Path("/home/zoujiarui/aiinfra/task4")
BASE = "candidate-012-compact-fc1-ragged-indexer-20261121T080219Z-2e299226467c.json"
EXT = "task4_operator_next.extension.OperatorWorkerExtension"
DERIVED = ("TASK4_WORKLOAD_GENERATION", "TASK4_WORKLOAD_SNAPSHOT_DIR")
PARENT_REMOVE = (*DERIVED, "TASK4_ATTENTION_NATIVE_LOAD", "TASK4_ATTENTION_NATIVE_GATE",
                 "TASK4_ATTENTION_PARALLEL_FOOTER", "TASK4_ATTENTION_PARALLEL_GATE",
                 "TASK4_PACKET_VECTOR", "TASK4_PACKET_VECTOR_GATE",
                 "TASK4_FC2_METADATA", "TASK4_FC2_METADATA_GATE")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def inside(path, directory):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(directory).resolve()):
        raise ValueError("Path outside expected directory: " + str(path))
    return path


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)
    return module


def pin_map(paths):
    result = {}
    for path, want in paths.items():
        path = Path(path).resolve()
        if not re.fullmatch(r"[0-9a-f]{64}", want) or digest(path) != want:
            raise ValueError("Source drift: " + str(path))
        result[str(path)] = want
    return result


def tree(path):
    # Pin the actual entire selected package, including generated artifacts.
    # New, missing or changed files invalidate preparation; do not regenerate
    # package caches/artifacts between preparation and activation validation.
    path = Path(path)
    return {str(p.resolve()): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}


def attention_matrix(evidence):
    if evidence.get("passed") is not True or evidence.get("status") != "GPU_gate_passed":
        raise ValueError("Completed attention GPU gate required")
    expected = {f"{mode}-long-r{n}" for mode in ("c4_fulltile", "c128_masked")
                for n in (64, 129, 1024, 4288)}
    expected |= {f"{mode}-{suffix}" for mode in ("c4_fulltile", "c128_masked")
                 for suffix in ("boundaries", "no-sink")}
    cases = evidence.get("cases", [])
    if len(cases) != 12 or {r.get("case", {}).get("id") for r in cases} != expected:
        raise ValueError("Full twelve-case attention matrix required")
    stages = {"eager", "history0_q_changed", "history0_KV_replaced",
              "graph_replay_changed_inputs_0", "graph_replay_changed_inputs_1",
              "graph_replay_changed_inputs_2"}
    for row in cases:
        checks = row.get("checks", [])
        if (row.get("passed") is not True or len(checks) != 6
                or {c.get("stage") for c in checks} != stages
                or not all(c.get("passed") is True for c in checks)
                or row.get("history1_unchanged") is not True
                or row.get("history1_KV_isolation") is not True):
            raise ValueError("Incomplete attention numerical, graph or isolation evidence")


def frozen_base(base_path, root):
    base = read(base_path)
    if base.get("id") != BASE.removesuffix(".json"):
        raise ValueError("Only the frozen candidate012 base is currently supported")
    launcher = load_file(root / "scripts/launch_workload_candidate.py", "next_workload_launcher")
    normalized = copy.deepcopy(base)
    normalized["id"] = launcher.SUPPORTED_TEMPLATES[launcher.COMBINATION_TEMPLATE]
    launcher.validate_template(normalized, root, launcher.COMBINATION_TEMPLATE)
    for key, value in {"TASK4_INDEXER_CALL_CAP": "1", "TASK4_INDEXER_RAGGED": "1",
                       "TASK4_INDEXER_RAGGED_MIN_ROWS": "384",
                       "TASK4_FC1_SCHEDULE_VARIANT": "paired_compact_a",
                       "TASK4_ATTENTION_NATIVE_LOAD": "1"}.items():
        if base["environment"].get(key) != value:
            raise ValueError("Unexpected base operator setting: " + key)
    hashes, chain, seen = {}, {}, set()
    current = base_path
    while current not in seen:
        seen.add(current)
        chain[str(current)] = digest(current)
        config = read(current)
        prov = config.get("provenance", {})
        hashes.update({str((root / rel).resolve()): sha for rel, sha in prov.get("sources", {}).items()})
        if "overlay_sha256" in prov:
            hashes[str(root / "runtime/patches/task4_indexer_call_cap/indexer_call_cap.py")] = prov["overlay_sha256"]
            hashes[str(root / "runtime/patches/task4_indexer_cap_worker/extension.py")] = prov["extension_sha256"]
        if not prov.get("source_config"):
            break
        current = inside(root / prov["source_config"], root)
        if digest(current) != prov["source_sha256"]:
            raise ValueError("Frozen parent config drift: " + str(current))
    else:
        raise ValueError("Cyclic frozen config ancestry")
    pins_path = root / "runtime/patches/task4_indexer_call_cap/source-pins.json"
    pins = read(pins_path)
    hashes[str(pins_path)] = digest(pins_path)
    sites = list(Path(base["argv"][0]).parent.parent.glob("lib/python*/site-packages"))
    if len(sites) != 1:
        raise ValueError("Ambiguous frozen interpreter site-packages")
    hashes.update({str(sites[0] / (module.replace(".", "/") + ".py")): sha
                   for module, sha in pins.items()})
    for key in ("indexer_gate", "indexer_api_gate", "indexer_shapes_gate"):
        path = inside(root / base["provenance"][key], root / "results")
        if read(path).get("passed") is not True:
            raise ValueError("Frozen indexer gate did not pass: " + key)
        hashes[str(path)] = digest(path)
    manifest_path = root / "runtime/patches/task4_fc1_schedule/manifest.json"
    manifest = read(manifest_path)
    hashes.update({str(Path(manifest["source"])): manifest["source_sha256"],
                   str(Path(manifest["helper_source"])): manifest["helper_sha256"]})
    hashes.update({str(manifest_path.parent / rel): sha for rel, sha in manifest["gate_sources"].items()})
    path = inside(base["environment"]["TASK4_FC1_SCHEDULE_GATE"], root / "results")
    gate = read(path)
    if gate.get("status") != "phase1_GPU_byte_exact_gate_passed" or gate.get("variant") != "paired_compact_a" or gate.get("swiglu_limit") != 10.0:
        raise ValueError("Frozen FC1 gate identity mismatch")
    for key in ("source", "source_sha256", "helper_source", "helper_sha256", "gate_sources"):
        if gate.get("source", {}).get(key) != manifest.get(key):
            raise ValueError("Frozen FC1 gate source mismatch: " + key)
    if gate.get("source", {}).get("variants", {}).get("paired_compact_a.py") != manifest["variants"]["paired_compact_a.py"]:
        raise ValueError("Frozen FC1 variant mismatch")
    required = {"full", "partial", "zero_rows", "zero_input", "mixed_scale", "mixed_bscale",
                "expert_tail", "clamp_active", "graph_live_change_1", "graph_live_change_2"}
    for m in (16, 64, 128):
        rows = [r for r in gate.get("cases", []) if r.get("source_m") == m]
        if len(rows) != len(required) or {r.get("case") for r in rows} != required or not all(
                r.get("exact_intermediate_bytes") and r.get("guards") and r.get("tile_pattern") == "ragged" for r in rows):
            raise ValueError("Incomplete frozen FC1 numerical matrix")
    timings = gate.get("timings", [])
    if len(timings) != 3 or {r.get("source_m") for r in timings} != {16, 64, 128} or not all(
            r.get("experts") == 64 and r.get("tile_pattern") == "ragged" for r in timings):
        raise ValueError("Incomplete frozen FC1 timing matrix")
    hashes[str(path)] = digest(path)
    return base, pin_map(hashes), chain



def parent_sources(base, root):
    patches = root / "runtime/patches"
    sites = list(Path(base["argv"][0]).parent.parent.glob("lib/python*/site-packages"))
    if len(sites) != 1:
        raise ValueError("Ambiguous retained parent site-packages")
    hashes = {}
    for name in ("balanced_k4_packet_20261115/source-pins.json",
                 "balanced_k4_20261115/source-pins.json",
                 "balanced_k4_20261115/ragged-source-pins.json",
                 "task4_workload_router/source-pins.json"):
        path = patches / name
        hashes[str(path)] = digest(path)
        for rel, sha in read(path).items():
            target = Path(rel) if Path(rel).is_absolute() else (
                root / rel if rel.startswith("runtime/") else sites[0] / "vllm" / rel)
            hashes[str(target)] = sha
    # Follow local Python imports as source text only. Include complete source
    # packages because install functions import additional siblings lazily.
    pending = ["balanced_k4_packet_20261115", "task4_indexer_cap_worker",
               "task4_workload_router", "task4_indexer_call_cap"]
    seen = set()
    roots = [patches, root / "runtime", root / "runtime/candidates/workload_router"]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for directory in roots:
            package = directory / name
            files = list(package.rglob("*.py")) if package.is_dir() else []
            single = directory / (name + ".py")
            if single.exists():
                files.append(single)
            for path in files:
                if any(part in ("__pycache__", "cache", "artifacts") for part in path.parts):
                    continue
                hashes[str(path)] = digest(path)
                try:
                    module = ast.parse(path.read_text())
                except (SyntaxError, UnicodeError):
                    raise ValueError("Cannot inspect retained parent source: " + str(path))
                for node in ast.walk(module):
                    if isinstance(node, ast.Import):
                        pending.extend(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        pending.append(node.module.split(".")[0])
    for path in (root / "runtime/candidates/workload_router").glob("*.py"):
        hashes[str(path)] = digest(path)
    for path in (root / "references/materialized-fc1-gate.json",
                 patches / "balanced_k4_packet_20261115/gate-evidence.json"):
        hashes[str(path)] = digest(path)
    return pin_map(hashes)


def selection_evidence(base, attention_gate, packet_gate, root, fc2_gate=None):
    patches = root / "runtime/patches"
    sources = parent_sources(base, root)
    next_dir = patches / "task4_operator_next"
    pins = read(next_dir / "source-pins.json")
    if set(pins) != {str(p.relative_to(next_dir)) for p in next_dir.rglob("*.py")}:
        raise ValueError("Operator source-pins do not cover the complete Python package")
    sources.update(pin_map({str(next_dir / rel): sha for rel, sha in pins.items()}))
    package_trees = {str(next_dir): tree(next_dir)}
    selected = {"attention": "parallel_footer" if attention_gate else "native_load",
                "packet_vector": bool(packet_gate), "fc2_metadata": bool(fc2_gate)}
    attention_package = patches / ("task4_attention_third" if attention_gate else "task4_attention_second")
    integration = load_file(attention_package / "integration.py", "next_attention_source_validation")
    manifest = integration.verify_sources()
    path = inside(attention_gate or base["environment"]["TASK4_ATTENTION_NATIVE_GATE"], root / "results")
    gate = read(path)
    attention_matrix(gate)
    modules = gate.get("modules", {})
    if any(modules.get(key) != manifest[key] for key in ("candidate_sha256", "upstream_sha256")) or modules.get("candidate_name") != manifest["module_name"]:
        raise ValueError("Attention GPU evidence source closure mismatch")
    if attention_gate:
        loader = load_file(next_dir / "attention_serving.py", "next_attention_gate_validation")
        loader.verify_gate(path, manifest)
    for key, directory in (("candidate_sha256", attention_package), ("upstream_sha256", Path(manifest["upstream"]))):
        sources.update(pin_map({str(directory / rel): sha for rel, sha in manifest[key].items()}))
    sources[str(path)] = digest(path)
    selected["attention_gate"] = str(path)
    selected["attention_gate_sha256"] = digest(path)
    selected["attention_module"] = manifest["module_name"]
    selected["attention_candidate_sha256"] = manifest["candidate_sha256"]
    package_trees[str(attention_package)] = tree(attention_package)
    if packet_gate:
        package = patches / "task4_packet_vector"
        integration = load_file(package / "integration.py", "next_packet_source_validation")
        manifest = integration.verify_sources()
        path = inside(packet_gate, root / "results")
        integration.verify_gate(path, manifest)
        sources.update(pin_map({str(Path(rel) if Path(rel).is_absolute() else package / rel): sha
                                for rel, sha in manifest["sources"].items()}))
        sources[str(path)] = digest(path)
        selected.update(packet_gate=str(path), packet_gate_sha256=digest(path), packet_sources=manifest["sources"])
        package_trees[str(package)] = tree(package)
    if fc2_gate:
        package = patches / "task4_fc2_serving"
        integration = load_file(package / "integration.py", "next_fc2_source_validation")
        manifest, candidate = integration.verify_sources()
        path = inside(fc2_gate, root / "results")
        integration.verify_gate(path, candidate)
        sources.update(pin_map(manifest["sources"]))
        sources.update(pin_map(candidate["sources"]))
        sources[str(path)] = digest(path)
        selected.update(fc2_gate=str(path), fc2_gate_sha256=digest(path),
            fc2_manifest_sha256=digest(package / "manifest.json"),
            fc2_candidate_manifest_sha256=digest(manifest["candidate_manifest"]),
            fc2_compile_closure_digest=hashlib.sha256(json.dumps(
                {"fc2": candidate["sources"], "serving": manifest["sources"]}, sort_keys=True).encode()).hexdigest())
        package_trees[str(package)] = tree(package)
        candidate_package = Path(manifest["candidate_manifest"]).parent
        package_trees[str(candidate_package)] = tree(candidate_package)
    for name in ("prepare_next_operator_candidate.py", "verify_next_operator_candidate.py",
                 "launch_candidate.py", "verify_workload_candidate.py", "launch_workload_candidate.py"):
        path = root / "scripts" / name
        sources[str(path)] = digest(path)
    return selected, pin_map(sources), package_trees


def expected_config(base, run_id, generation, created, selection, root):
    cfg = copy.deepcopy(base)
    out = root / "results" / run_id
    cfg.update(id=run_id, created_utc=created, log=str(out / "service.log"), reference_pid=None)
    cfg["argv"][cfg["argv"].index("--worker-extension-cls") + 1] = EXT
    i = cfg["argv"].index("--profiler-config") + 1
    profiler = json.loads(cfg["argv"][i])
    profiler["torch_profiler_dir"] = str(out / "profiles")
    cfg["argv"][i] = json.dumps(profiler)
    env = cfg["environment"]
    for key in DERIVED:
        env.pop(key, None)
    for key in ("TASK4_ATTENTION_NATIVE_LOAD", "TASK4_ATTENTION_NATIVE_GATE",
                "TASK4_ATTENTION_PARALLEL_FOOTER", "TASK4_ATTENTION_PARALLEL_GATE",
                "TASK4_PACKET_VECTOR", "TASK4_PACKET_VECTOR_GATE",
                "TASK4_FC2_METADATA", "TASK4_FC2_METADATA_GATE"):
        env.pop(key, None)
    env.update(TASK3_WORKER_EXTENSION_CLS=EXT, TASK4_LAUNCH_GENERATION=generation,
               TASK4_WORKLOAD_SNAPSHOT_ROOT=str(out / "workload-snapshots"))
    if selection["attention"] == "parallel_footer":
        env.update(TASK4_ATTENTION_PARALLEL_FOOTER="1", TASK4_ATTENTION_PARALLEL_GATE=selection["attention_gate"])
    else:
        env.update(TASK4_ATTENTION_NATIVE_LOAD="1", TASK4_ATTENTION_NATIVE_GATE=selection["attention_gate"])
    if selection["packet_vector"]:
        env.update(TASK4_PACKET_VECTOR="1", TASK4_PACKET_VECTOR_GATE=selection["packet_gate"])
    if selection["fc2_metadata"]:
        env.update(TASK4_FC2_METADATA="1", TASK4_FC2_METADATA_GATE=selection["fc2_gate"])
    cfg["changes"] = ["Frozen candidate012 engine settings and retained cap, ragged indexer and paired compact FC1.",
                      "Fresh source-gated operator composition: " + selection["attention"] +
                      (" plus vector packet producer" if selection["packet_vector"] else "") +
                      (" plus FC2 metadata/address reuse." if selection["fc2_metadata"] else ".")]
    return cfg


def prepare(base=BASE, attention_gate=None, packet_gate=None, root=ROOT, fc2_gate=None):
    root = Path(root).resolve()
    if not attention_gate and not packet_gate and not fc2_gate:
        raise ValueError("At least one new attention, packet or FC2 gate is required")
    base_path = inside(Path(base) if Path(base).is_absolute() else root / "configs" / base, root / "configs")
    frozen, sources, chain = frozen_base(base_path, root)
    selection, selected_sources, trees = selection_evidence(frozen, attention_gate, packet_gate, root, fc2_gate)
    sources.update(selected_sources)
    generation = uuid.uuid4().hex
    now = datetime.datetime.now(datetime.timezone.utc)
    run_id = "candidate-next-operators-" + now.strftime("%Y%m%dT%H%M%SZ") + "-" + generation[:12]
    cfg = expected_config(frozen, run_id, generation, now.isoformat(), selection, root)
    cfg["provenance"] = dict(schema=1, source_config=str(base_path.relative_to(root)),
        source_sha256=digest(base_path), frozen_config_chain=chain, selection=selection,
        sources=sources, package_trees=trees, status="prepared-not-launched",
        model_correctness="pending", formal_performance_gain=None)
    path = root / "configs" / (run_id + ".json")
    if (root / "results" / run_id).exists():
        raise FileExistsError("Fresh output directory required")
    with path.open("x") as stream:
        json.dump(cfg, stream, indent=2)
        stream.write("\n")
    return dict(id=run_id, generation=generation, config=str(path), prepared_only=True,
        launch_command=["env", *(item for key in PARENT_REMOVE for item in ("-u", key)),
                        str(Path(frozen["argv"][0])), str(root / "scripts/launch_candidate.py"), path.name],
        verifier_command=[str(Path(frozen["argv"][0])), str(root / "scripts/verify_next_operator_candidate.py"), run_id, "--run"],
        parent_environment_remove=list(PARENT_REMOVE), performance_claim=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--attention-gate")
    parser.add_argument("--packet-gate")
    parser.add_argument("--fc2-gate")
    parser.add_argument("--prepare-only", action="store_true", help="Preparation is always the only supported action")
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.base, args.attention_gate, args.packet_gate, fc2_gate=args.fc2_gate), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
