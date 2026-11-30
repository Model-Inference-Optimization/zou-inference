"""CPU-only audits for organization benchmark artifacts and a locked three-suite run.

Archive audit: python3 scripts/audit_full_benchmark_suite.py ARTIFACT_DIR [--output NEW_JSON]
Before fullsuite submission:
  --init-lock RUN --url URL --runner-sha SHA --profile-sha PROFILE=SHA (three times)
  --stamp RUN/LABEL             # before each official job is submitted
After collection:
  --suite RUN --entry synthetic=LABEL --entry prose=LABEL --entry agentx=LABEL
Compare eligible points without mixing contracts:
  ARTIFACT_DIR --reference REFERENCE_ARTIFACT_DIR
Never edits an existing result, lock, stamp or audit; no CUDA imports or job/network calls.
"""
import argparse, collections, datetime, hashlib, json, math, os, re, sys
from pathlib import Path
ROOT = Path("/home/zoujiarui/aiinfra/task4")
CONCURRENCIES = [1, 4, 8, 32, 64]
PROFILES = {"synthetic": "synthetic-v1", "prose": "prose-v1", "agentx": "agentx-256k-v1"}
ARTIFACTS = ["result.json", "runner.json", "requests.jsonl", "runner.log",
             "chart.png", "report.html", "config.toml", "benchmark.json"]
HASH = re.compile(r"^[0-9a-f]{64}$")

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()
def read(path):
    return json.loads(Path(path).read_text())
def inside(path, base=ROOT):
    p = Path(path).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError("Path outside permitted root: " + str(p))
    return p
def result_path(value):
    p = Path(value)
    if not p.is_absolute():
        p = ROOT / "results" / p
    return inside(p, ROOT / "results")
def save(path, data):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
def same_number(a, b):
    return number(a) and number(b) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-6)
def succeeded(row):
    return row.get("http_status") == 200 and not row.get("err") and not row.get("error_kind")
def ledger(rows):
    ok = [r for r in rows if succeeded(r)]
    def total(name, known):
        if any(not r.get(known) or not number(r.get(name)) for r in ok):
            return None
        return sum(r[name] for r in ok)
    return {
        "requests": len(rows), "requests_ok": len(ok), "requests_err": len(rows) - len(ok),
        "http_status": dict(collections.Counter(str(r.get("http_status")) for r in rows)),
        "errors_by_kind": dict(collections.Counter(str(r.get("error_kind", "unspecified"))
                                                   for r in rows if not succeeded(r))),
        "by_tag": dict(collections.Counter(str(r.get("tag")) for r in rows)),
        "finish": dict(collections.Counter(str(r.get("finish")) for r in rows)),
        "output_tokens_success": total("out_tokens", "output_usage_known"),
        "input_tokens_success": total("in_tokens", "input_usage_known"),
        "cached_tokens_success": total("cached_tokens", "cache_usage_known"),
        "unknown_output_usage": sum(not r.get("output_usage_known") for r in ok),
        "unknown_input_usage": sum(not r.get("input_usage_known") for r in ok),
        "unknown_cache_usage": sum(not r.get("cache_usage_known") for r in ok),
        "target_osl_mismatches": sum(r.get("out_tokens") != r.get("target_osl")
                                   for r in ok if r.get("target_osl") is not None),
        "context_overflow": sum(bool(r.get("overflow")) for r in rows),
    }
def manifest_audit(base):
    p = base / "artifact-manifest.json"
    if not p.exists():
        return {"passed": False, "reason": "missing artifact-manifest.json"}
    items = read(p)
    if not isinstance(items, list):
        return {"passed": False, "reason": "manifest is not a list"}
    names = [x.get("name") for x in items]
    checks = {}
    for name in ARTIFACTS:
        matches = [x for x in items if x.get("name") == name]
        f = base / name
        checks[name] = (len(matches) == 1 and "fetch_failed" not in matches[0] and
                        f.is_file() and matches[0].get("bytes") == f.stat().st_size and
                        matches[0].get("stored_sha256") == sha(f))
    return {"passed": len(names) == len(ARTIFACTS) and all(checks.values()), "checks": checks}

def audit_directory(directory):
    base = result_path(directory)
    result, runner, benchmark = (read(base / n) for n in ["result.json", "runner.json", "benchmark.json"])
    terminal_path = base / "terminal-status.json"
    terminal = read(terminal_path) if terminal_path.exists() else {}
    rows = []
    with (base / "requests.jsonl").open() as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Request is not an object at line " + str(line_no))
                rows.append(row)
    points = result.get("points") or []
    loads = [p.get("load") for p in points]
    grouped = collections.defaultdict(list)
    orphaned, bad_indices, bad_measured = [], [], 0
    for index, row in enumerate(rows):
        load = row.get("point")
        if load not in loads:
            orphaned.append(index)
            continue
        expected_index = loads.index(load)
        if row.get("point_index") != expected_index:
            bad_indices.append(index)
        if row.get("measured") not in (True, False) or not isinstance(row.get("measured"), bool):
            bad_measured += 1
        grouped[load].append(row)
    output = []
    for point_index, point in enumerate(points):
        load = point.get("load")
        match = re.fullmatch(r"concurrency=(\d+)", str(load))
        records = grouped.get(load, [])
        formal = [r for r in records if r.get("measured") is True]
        nonmeasured = [r for r in records if r.get("measured") is False]
        fstat, nstat = ledger(formal), ledger(nonmeasured)
        agg = point.get("agg") or {}
        duration = agg.get("measurement_duration_s")
        window = [r.get("window_out_tokens") for r in formal if succeeded(r)]
        known = bool(formal) and all(number(v) and v >= 0 for v in window)
        cutoff = sum(window) if known else None
        window_tps = cutoff / duration if known and number(duration) and duration > 0 else None
        full_output = fstat["output_tokens_success"]
        full_tps = full_output / point["window_s"] if (
            number(full_output) and number(point.get("window_s")) and point["window_s"] > 0) else None
        cache = (fstat["cached_tokens_success"] / fstat["input_tokens_success"]
                 if number(fstat["cached_tokens_success"]) and
                 number(fstat["input_tokens_success"]) and fstat["input_tokens_success"] > 0 else None)
        expected_duration = result.get("request", {}).get("duration_s")
        complete_timestamps = bool(formal) and all(
            number(row.get("start")) and number(row.get("e2e")) for row in formal)
        raw_full_window = (max(row["start"] + row["e2e"] for row in formal) -
                           min(row["start"] for row in formal)) if complete_timestamps else None
        checks = {
            "concurrency_load": match is not None,
            "has_formal_requests": bool(formal),
            "counts_reconcile": fstat["requests"] == point.get("requests_sent") and
                fstat["requests_ok"] == point.get("requests_ok") and fstat["requests_err"] == point.get("requests_err"),
            "all_formal_succeeded": fstat["requests_err"] == 0 and bool(formal),
            "all_nonmeasured_succeeded": nstat["requests_err"] == 0,
            "formal_window_usage_known": known,
            "window_accounting_matches": same_number(window_tps, agg.get("output_tps_window")),
            "full_output_accounting_matches": same_number(full_tps, agg.get("output_tps")),
            "full_window_timestamps_match": same_number(raw_full_window, point.get("window_s")),
            "configured_duration_matches": same_number(duration, expected_duration),
            "cache_accounting_matches": same_number(cache, agg.get("cache_hit")),
            "output_usage_known": fstat["unknown_output_usage"] == 0,
            "input_usage_known": fstat["unknown_input_usage"] == 0,
            "cache_usage_known": fstat["unknown_cache_usage"] == 0,
            "exact_output_targets": fstat["target_osl_mismatches"] == 0,
            "no_context_overflow": fstat["context_overflow"] == 0,
        }
        output.append({
            "point_index": point_index, "load": load,
            "concurrency": int(match.group(1)) if match else None,
            "passed": all(checks.values()), "checks": checks,
            "formal": fstat, "nonmeasured": nstat,
            "window_accounting": {"successful_output_tokens_at_cutoff": cutoff,
                "measurement_duration_s": duration, "recomputed_output_tps_window": window_tps,
                "reported_output_tps_window": agg.get("output_tps_window")},
            "full_accounting": {"output_tokens_success": full_output,
                "first_dispatch_to_last_request_end_s": point.get("window_s"),
                "request_timestamps_recomputed_window_s": raw_full_window,
                "recomputed_output_tps": full_tps, "reported_output_tps": agg.get("output_tps")},
            "recomputed_token_weighted_cache_hit": cache,
            "official": {"agg": agg, "dist": point.get("dist"), "by_tag": point.get("by_tag"),
                         "errors_by_kind": point.get("errors_by_kind"), "errors_top": point.get("errors_top")},
        })
    manifest = manifest_audit(base)
    req = result.get("request") or {}
    benchmark_hashes = ("profile_sha256", "runner_sha256", "parameters_sha256", "fingerprint")
    checks = {
        "official_valid": result.get("valid") is True,
        "terminal_completed": terminal.get("status") == "completed",
        "full_artifacts_verified": manifest["passed"],
        "benchmark_identity_matches_artifact": result.get("benchmark") == benchmark,
        "benchmark_hashes_present": all(HASH.fullmatch(str(benchmark.get(k, ""))) for k in benchmark_hashes),
        "runner_points_match_result": runner.get("points") == result.get("points"),
        "runner_config_matches_result": runner.get("config") == result.get("config"),
        "continuous_usage": req.get("continuous_usage") is True and
                            runner.get("config", {}).get("api", {}).get("continuous_usage") is True,
        "unique_points": len(loads) == len(set(loads)),
        "point_request_mapping_exact": not orphaned and not bad_indices and not bad_measured,
        "all_points_passed": bool(output) and all(x["passed"] for x in output),
        "request_concurrency_matches_points": req.get("concurrency") == [x["concurrency"] for x in output],
        "cache_isolation_enabled": result.get("cache_isolation", {}).get("enabled") is True,
        "cache_scopes_present_and_unique": len({
            x.get("scope") for x in result.get("cache_isolation", {}).get("points", [])
        }) == len(points) and all(
            x.get("scope") for x in result.get("cache_isolation", {}).get("points", [])),
        "cache_point_scopes_match": [
            x.get("load") for x in result.get("cache_isolation", {}).get("points", [])
        ] == loads,
    }
    return {
        "schema_version": 1, "generated_utc": utc(), "directory": str(base),
        "passed": all(checks.values()), "checks": checks,
        "terminal_status": terminal.get("status"), "job_id": terminal.get("id"),
        "profile": benchmark.get("profile"), "benchmark": benchmark,
        "request_identity": {k: req.get(k) for k in ["url", "model", "gpus", "profile", "suite", "concurrency"]},
        "official_metric_notes": result.get("metric_notes"),
        "warnings": result.get("warnings"), "artifact_manifest": manifest,
        "artifact_sha256": {n: sha(base/n) for n in ARTIFACTS if (base/n).is_file()},
        "unassigned_requests": len(orphaned), "bad_point_index_requests": len(bad_indices),
        "bad_measured_flags": bad_measured, "points": output,
        "quality_limitations": "Request/usage correctness only; not full-model numerical equivalence or task quality.",
    }

def config_snapshot(run, live=False):
    run = result_path(run)
    cfg_path = ROOT / "configs" / (run.name + ".json")
    effective_path, launch_path = run / "effective-config.json", run / "launch.json"
    cfg, effective, launch = read(cfg_path), read(effective_path), read(launch_path)
    if cfg != effective or cfg.get("id") != run.name:
        raise ValueError("Prepared/effective/run identity differs")
    if launch.get("config_sha256") != sha(cfg_path) or launch.get("id") != run.name:
        raise ValueError("Launch configuration hash differs")
    if cfg.get("gpu_ids") != [4, 5, 6, 7] or launch.get("gpu_ids") != [4, 5, 6, 7]:
        raise ValueError("Expected physical GPU4-7 only")
    sources = cfg.get("provenance", {}).get("sources", {})
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Source-pinned configuration required")
    hashes = {}
    for name, expected in sources.items():
        p = Path(name)
        if not p.is_absolute():
            p = ROOT / p
        if not HASH.fullmatch(str(expected)) or sha(p) != expected:
            raise ValueError("Pinned source drift: " + name)
        hashes[name] = expected
    package_trees = cfg.get("provenance", {}).get("package_trees", {})
    if not isinstance(package_trees, dict):
        raise ValueError("Package tree provenance must be a mapping")
    for directory, expected in package_trees.items():
        directory = inside(directory)
        actual = {str(p.resolve()): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}
        if actual != expected:
            raise ValueError("Frozen package inventory/hash drift: " + str(directory))
    argv = cfg["argv"]
    flag = "--served-model-name"
    if flag not in argv:
        raise ValueError("Missing served model name")
    pid = int(launch["pid"])
    info = None
    if live:
        proc = Path("/proc") / str(pid)
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z" or proc.stat().st_uid != os.getuid():
            raise ValueError("Service owner/state mismatch")
        command = [x.decode() for x in (proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
        if command != argv:
            raise ValueError("Live service argv differs")
        env = dict(x.split(b"=",1) for x in (proc/"environ").read_bytes().split(b"\0") if b"=" in x)
        if env.get(b"CUDA_VISIBLE_DEVICES") != b"4,5,6,7":
            raise ValueError("Live selected GPU environment differs")
        if any(env.get(k.encode()) != str(v).encode() for k,v in cfg.get("environment",{}).items()):
            raise ValueError("Live configured environment differs")
        info = {"pid": pid, "start_ticks": int(stat[19]), "uid": proc.stat().st_uid}
    return {"run": run.name, "config_sha256": sha(cfg_path), "effective_config_sha256": sha(effective_path),
            "launch_sha256": sha(launch_path), "sources": hashes, "package_trees": package_trees,
            "gpu_ids": [4,5,6,7], "gpus": 4, "model": argv[argv.index(flag)+1],
            "process": info}

def stable_snapshot(snapshot):
    return {k:v for k,v in snapshot.items() if k != "process"}
def init_lock(args):
    run = result_path(args.init_lock)
    snap = config_snapshot(run, live=True)
    profiles = dict(parse_pair(x) for x in args.profile_sha)
    if set(profiles) != set(PROFILES.values()) or not all(HASH.fullmatch(v) for v in profiles.values()):
        raise ValueError("Supply all three exact profile SHA256 values")
    if not HASH.fullmatch(args.runner_sha or "") or not args.url:
        raise ValueError("Supply runner SHA256 and URL")
    obj = {"schema_version":1, "created_utc":utc(), "snapshot":snap,
           "url":args.url, "profile_sha256":profiles, "runner_sha256":args.runner_sha,
           "concurrency":CONCURRENCIES}
    target = run / "full-suite.lock.json"
    save(target, obj)
    return {"lock": str(target), "sha256": sha(target)}
def stamp(directory):
    directory = result_path(directory)
    run = directory.parent
    lock_path = run / "full-suite.lock.json"
    lock = read(lock_path)
    snap = config_snapshot(run, live=True)
    if stable_snapshot(snap) != stable_snapshot(lock["snapshot"]) or snap["process"] != lock["snapshot"]["process"]:
        raise ValueError("Live configuration/process drift from suite lock")
    if (directory/"submission.json").exists() or (directory/"result.json").exists():
        raise ValueError("Service stamp must precede submission, not be backfilled")
    target = directory/"service-lock.json"
    save(target, {"schema_version":1, "captured_utc":utc(), "full_suite_lock_sha256":sha(lock_path),
                  "snapshot":snap})
    return {"stamp":str(target), "sha256":sha(target)}
def parse_pair(text):
    if "=" not in text:
        raise ValueError("Expected key=value")
    return text.split("=",1)

def suite_audit(args):
    run = result_path(args.suite)
    lock_path = run/"full-suite.lock.json"
    lock = read(lock_path)
    snap = config_snapshot(run)
    entries = dict(parse_pair(x) for x in args.entry)
    if len(args.entry) != 3 or set(entries) != set(PROFILES):
        raise ValueError("Specify exactly synthetic=LABEL, prose=LABEL, agentx=LABEL")
    reports, identities, jobs = {}, [], []
    all_checks = {
        "same_locked_config_and_sources":stable_snapshot(snap) == stable_snapshot(lock["snapshot"]),
        "lock_all_concurrency":lock.get("concurrency") == CONCURRENCIES,
        "lock_all_profiles":set(lock.get("profile_sha256",{})) == set(PROFILES.values()),
    }
    for kind, label in entries.items():
        directory = inside(run/label, run)
        if directory == run:
            raise ValueError("Artifact label must be a child")
        report = audit_directory(directory)
        submission, stamp_obj = read(directory/"submission.json"), read(directory/"service-lock.json")
        t0 = datetime.datetime.fromisoformat(stamp_obj["captured_utc"])
        t1 = datetime.datetime.fromisoformat(submission["submitted_at_utc"])
        bm = report["benchmark"]
        identity = report["request_identity"]
        checks = {
            "artifact_audit_passed":report["passed"],
            "all_five_concurrency_points":[x["concurrency"] for x in report["points"]] == CONCURRENCIES,
            "requested_all_five_concurrency":submission["request"].get("concurrency") == CONCURRENCIES,
            "correct_profile":report["profile"] == PROFILES[kind],
            "profile_matches_lock":bm.get("profile_sha256") == lock["profile_sha256"][PROFILES[kind]],
            "runner_matches_lock":bm.get("runner_sha256") == lock["runner_sha256"],
            "same_service_run":submission.get("service_run") == run.name,
            "same_url":identity.get("url") == lock["url"] == submission["request"].get("url"),
            "same_model":identity.get("model") == lock["snapshot"]["model"] == submission["request"].get("model"),
            "same_gpu_count":identity.get("gpus") == lock["snapshot"]["gpus"] == submission["request"].get("gpus"),
            "same_config_lock":stamp_obj.get("full_suite_lock_sha256") == sha(lock_path),
            "same_service_snapshot":stamp_obj.get("snapshot") == lock["snapshot"],
            "stamp_precedes_submission":t0 <= t1,
            "job_identity":submission.get("job_id") == report["job_id"],
        }
        jobs.append(report["job_id"])
        reports[kind] = {"checks":checks, "passed":all(checks.values()), "audit":report}
    all_checks["three_distinct_jobs"] = len(set(jobs)) == 3 and all(jobs)
    all_checks["all_three_suites_passed"] = all(x["passed"] for x in reports.values())
    return {"schema_version":1,"generated_utc":utc(),"run":run.name,"passed":all(all_checks.values()),
            "checks":all_checks,"lock_sha256":sha(lock_path),"entries":reports,
            "qualification":"One locked configuration across all three complete five-point official jobs; no points spliced from other runs."}

def comparable_contract(bm):
    """Concurrency list only selects independent isolated points; all workload knobs must match."""
    return {k:v for k,v in bm.items() if k not in
            {"fingerprint","parameters_sha256","profile_overrides","parameters"}} | {
        "parameters":{k:v for k,v in bm.get("parameters",{}).items() if k != "concurrency"},
        "nonconcurrency_overrides":{k:v for k,v in bm.get("profile_overrides",{}).items() if k != "concurrency"}}
def compare(candidate, reference):
    same_contract = comparable_contract(candidate["benchmark"]) == comparable_contract(reference["benchmark"])
    ref_points = {p["concurrency"]:p for p in reference["points"]}
    rows = []
    for c in candidate["points"]:
        r = ref_points.get(c["concurrency"])
        eligible = bool(same_contract and r and c["passed"] and r["passed"] and
                        candidate["passed"] and reference["passed"])
        cv = c["window_accounting"]["reported_output_tps_window"]
        rv = r["window_accounting"]["reported_output_tps_window"] if r else None
        rows.append({"concurrency":c["concurrency"],"eligible":eligible,
                     "candidate_output_tps_window":cv,"reference_output_tps_window":rv,
                     "delta_percent":100*(cv/rv-1) if eligible and number(rv) and rv>0 else None,
                     "reason":None if eligible else "Contract, point, validity, errors or accounting differs/missing"})
    return {"same_workload_contract":same_contract,
            "point_isolation_required":True,
            "concurrency_selection_difference_allowed":"Only selector list; all workload knobs, profile/assets/runner hashes must match.",
            "points":rows,"qualification":"Single observations; no statistical significance claim."}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", nargs="?")
    p.add_argument("--output",type=Path)
    p.add_argument("--reference")
    p.add_argument("--suite")
    p.add_argument("--entry",action="append",default=[])
    p.add_argument("--init-lock")
    p.add_argument("--stamp")
    p.add_argument("--url")
    p.add_argument("--runner-sha")
    p.add_argument("--profile-sha",action="append",default=[])
    args = p.parse_args(argv)
    if sum(bool(x) for x in [args.directory,args.suite,args.init_lock,args.stamp]) != 1:
        p.error("Select one of ARTIFACT_DIR, --suite, --init-lock, --stamp")
    if args.init_lock:
        report = init_lock(args)
    elif args.stamp:
        report = stamp(args.stamp)
    elif args.suite:
        report = suite_audit(args)
    else:
        report = audit_directory(args.directory)
        if args.reference:
            report["comparison"] = compare(report,audit_directory(args.reference))
    if args.output:
        save(args.output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report.get("passed",True) else 1
if __name__ == "__main__":
    raise SystemExit(main())
