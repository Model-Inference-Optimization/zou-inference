"""Run the official Task4 AgentX profile at all five concurrency levels."""
import argparse
import fcntl
from pathlib import Path
import json
import os
import re
import subprocess
from urllib.request import Request, urlopen

from audit_full_benchmark_suite import audit_directory
from recover_official_job import collect_terminal, save, status_identity, TERMINAL
from run_qnorm_official_suite import Client, ROOT, URL, now, read, sha, write

PROFILE = "agentx-256k-v1"
QUIC_URL = "https://kate-fewer-farm-fine.trycloudflare.com/v1"
REFERENCE = ROOT / "results/candidate-cap128-reserve2g-20261123T014437Z-b9b6681e0665/agentx-all-levels"
HISTORICAL = read(REFERENCE / "result.json")
CONCURRENCY = [1, 4, 8, 32, 64]
CONTRACT_KEYS = ("profile_sha256", "parameters_sha256", "runner_sha256", "assets_sha256", "fingerprint")
METRIC = re.compile(r'^vllm:num_requests_(?:running|waiting)\{[^}]+\}\s+(\S+)')
INDEXER_MARKER = "[task4-indexer-call-cap] "


def service_snapshot(out, require_idle=False):
    config_path = ROOT / "configs" / (out.name + ".json")
    launch = read(out / "launch.json")
    cfg = read(config_path)
    if (cfg != read(out / "effective-config.json") or launch["config_sha256"] != sha(config_path.read_bytes())
            or cfg["id"] != out.name or launch["id"] != out.name or cfg["gpu_ids"] != [4, 5, 6, 7]
            or launch["gpu_ids"] != [4, 5, 6, 7]):
        raise RuntimeError("Unexpected Task4 launch/config identity")
    unit = "task4-model-" + out.name + ".service"
    cgroup = subprocess.check_output(["systemctl", "--user", "show", "-p", "ControlGroup", "--value", unit], text=True).strip()
    if not cgroup.endswith("/task4-codex.slice/" + unit):
        raise RuntimeError("Unexpected model service cgroup")

    def check_pid(pid):
        p = Path("/proc") / str(pid)
        affinity = os.sched_getaffinity(pid)
        if (p.stat().st_uid != os.getuid() or ("0::" + cgroup) not in (p / "cgroup").read_text().splitlines()
                or not affinity or not affinity <= set(range(96, 192))):
            raise RuntimeError("Unexpected model worker scope")
        return int((p / "stat").read_text().rsplit(")", 1)[1].split()[19])

    pid = launch["pid"]
    start = check_pid(pid)
    proc = Path("/proc") / str(pid)
    argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    env = dict(part.split(b"=", 1) for part in (proc / "environ").read_bytes().split(b"\0") if b"=" in part)
    if (argv != cfg["argv"] or env.get(b"CUDA_VISIBLE_DEVICES") != b"4,5,6,7"
            or any(env.get(k.encode()) != str(v).encode() for k, v in cfg["environment"].items())):
        raise RuntimeError("Live launch differs from recorded configuration")
    provenance = cfg["provenance"]
    site = Path(argv[0]).parent.parent / "lib/python3.12/site-packages"
    pinned = {site / (name.replace(".", "/") + ".py"): digest for name, digest in provenance["source_pins"].items()}
    for name, key in (
        ("runtime/patches/task4_indexer_call_cap/indexer_call_cap.py", "overlay_sha256"),
        ("runtime/patches/task4_indexer_cap_worker/extension.py", "extension_sha256"),
    ):
        pinned[ROOT / name] = provenance[key]
    if any(sha(path.read_bytes()) != digest for path, digest in pinned.items()):
        raise RuntimeError("Peak006 indexer source pin drift")
    active_files = list((ROOT / "runtime/candidates/workload_router").glob("*.py"))
    active_files += list((ROOT / "runtime/patches/task4_workload_router").glob("*.py"))
    active_files += [ROOT / "runtime/reference_bootstrap.py", Path(__file__).resolve()]
    pinned.update({p: sha(p.read_bytes()) for p in active_files})
    if "experiment_overlay" in provenance:
        overlay = ROOT / provenance["experiment_overlay"]
        if not overlay.is_relative_to(ROOT / "runtime" / "patches"):
            raise RuntimeError("Scheduler overlay must be part of Task4")
        digest = sha(overlay.read_bytes())
        if digest != provenance["experiment_overlay_sha256"]:
            raise RuntimeError("Candidate scheduler source drift")
        pinned[overlay] = digest


    with (out / "service.log").open() as log:
        workers = [json.loads(line.split(INDEXER_MARKER, 1)[1]) for line in log if INDEXER_MARKER in line]
    if (len(workers) != 4 or {w["data_parallel_rank"] for w in workers} != set(range(4))
            or any(w["installer"]["cap_bytes"] != 268435456 or w["source_pins"] != provenance["source_pins"]
                   or w["launch_generation"] != cfg["environment"]["TASK4_LAUNCH_GENERATION"]
                   or not w["active"] for w in workers)):
        raise RuntimeError("Unexpected peak006 worker activation")
    gpu_command = ["nvidia-smi", "-i", "4,5,6,7", "--format=csv,noheader"]
    gpu_uuids = subprocess.check_output(gpu_command + ["--query-gpu=uuid"], text=True).splitlines()
    gpu_procs = subprocess.check_output(gpu_command + ["--query-compute-apps=pid,gpu_uuid"], text=True).splitlines()
    observed = {uuid: int(number) for number, uuid in (row.split(", ") for row in gpu_procs)}
    expected = {gpu_uuids[w["data_parallel_rank"]]: w["pid"] for w in workers}
    if len(gpu_procs) != 4 or observed != expected:
        raise RuntimeError("Unexpected physical GPU worker mapping")
    if require_idle:
        with urlopen("http://127.0.0.1:8001/metrics", timeout=8) as response:
            active = [float(m.group(1)) for line in response if (m := METRIC.match(line.decode()))]
        if len(active) != 8 or any(active):
            raise RuntimeError("Task4 model queue is not drained")
    return {
        "run": out.name, "model": argv[argv.index("--served-model-name") + 1], "gpus": 4,
        "config_sha256": launch["config_sha256"], "pid": pid, "start_ticks": start, "cgroup": cgroup,
        "workers": [{"pid": w["pid"], "start_ticks": check_pid(w["pid"]), "rank": w["data_parallel_rank"]}
                    for w in sorted(workers, key=lambda row: row["data_parallel_rank"])],
        "sources": {str(path): digest for path, digest in pinned.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--transport", choices=("historical", "quic"), required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"agentx-peak006-[a-zA-Z0-9-]+", args.run):
        raise ValueError("Expected a Task4 peak006 run ID")
    url = QUIC_URL if args.transport == "quic" else URL
    out = ROOT / "results" / args.run
    dest = out / ("agentx-all-levels-" + args.transport)
    dest.mkdir(exist_ok=True)
    owner = (dest / "controller.lock").open("a")
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    client = Client()
    if (dest / "summary.json").exists():
        return int(not read(dest / "summary.json")["passed"])
    if (dest / "submission.json").exists():
        saved = read(dest / "submission.json")
        job, request = saved["job_id"], saved["request"]
        if saved["service_run"] != args.run or request["url"] != url or request["concurrency"] != CONCURRENCY:
            raise RuntimeError("Saved run or transport differs")
        snapshot = read(dest / "service-lock.json")["snapshot"]
    else:
        if (dest / "submission-intent.json").exists():
            raise RuntimeError("Benchmark POST already attempted. Reconcile the saved intent before resubmitting.")
        snapshot = service_snapshot(out, require_idle=True)
        profiles = client.json("/v1/profiles")["profiles"]
        current = next(row for row in profiles if row["id"] == PROFILE)
        contract = HISTORICAL["benchmark"]
        if current["sha256"] != contract["profile_sha256"]:
            raise RuntimeError("AgentX profile drift")
        urls = {URL, QUIC_URL}
        jobs = client.json("/v1/jobs?limit=100")["jobs"]
        if any(j["status"] not in TERMINAL and j.get("spec", {}).get("url", "").rstrip("/") in urls for j in jobs):
            raise RuntimeError("A Task4 benchmark is already active")
        key = client.auth["model_gateway_key"]
        with urlopen(Request(url + "/models", headers={"Authorization": "Bearer " + key}), timeout=15) as response:
            if snapshot["model"] not in {item["id"] for item in json.load(response)["data"]}:
                raise RuntimeError("Gateway model identity differs")
        request = dict(profile=PROFILE, url=url, model=snapshot["model"], gpus=4, concurrency=CONCURRENCY,
                       continuous_usage=HISTORICAL["config"]["api"]["continuous_usage"])
        save(dest / "service-lock.json", dict(captured_utc=now(), snapshot=snapshot, contract=contract, url=url))
        save(dest / "submission-intent.json", dict(created_utc=now(), service_run=args.run, request=request))
        raw = client.api("/v1/jobs", body={**request, "api_key": key}, timeout=60)
        response = json.loads(client.redact(raw))
        job = response["id"]
        save(dest / "submission.json", dict(submitted_at_utc=now(), job_id=job, service_run=args.run,
                                           request=request, profile=current, response=response))
        (dest / "job-id.txt").write_text(job + "\n")
    if not re.fullmatch(r"[0-9a-f]{32}", job):
        raise ValueError("Invalid AgentX job ID")
    # The job API omits false-valued continuous_usage in its spec. Check it
    # in the final runner config, where both values are represented.
    plan = dict(job_id=job, request_identity={
        k: v for k, v in request.items() if k != "continuous_usage"
    })
    print(json.dumps(dict(utc=now(), job_id=job, run=args.run, transport=args.transport)), flush=True)
    while True:
        raw = client.get("/v1/jobs/" + job + "?wait_s=25", timeout=45)
        status = json.loads(raw)
        status_identity(status, plan)
        write(dest / "latest-status.json", json.loads(client.redact(raw)))
        progress = status.get("progress") or {}
        print(json.dumps(dict(utc=now(), job_id=job, status=status["status"],
                              progress={k: progress.get(k) for k in
                                        ("phase", "elapsed_s", "inflight", "requests_finished", "requests_ok")})), flush=True)
        if status["status"] in TERMINAL:
            break
    artifacts = collect_terminal(dest, plan, status, client)
    summary = dict(job_id=job, terminal=status["status"], artifacts=artifacts, passed=False)
    if status["status"] == "completed" and artifacts["complete"]:
        result = read(dest / "result.json")
        summary["same_contract"] = {k: result["benchmark"].get(k) == HISTORICAL["benchmark"].get(k)
                                    for k in CONTRACT_KEYS}
        summary["same_continuous_usage"] = result["config"]["api"]["continuous_usage"] == request["continuous_usage"]
        try:
            summary["same_live_service"] = service_snapshot(out, require_idle=True) == snapshot
        except (ProcessLookupError, FileNotFoundError) as exc:
            summary["same_live_service"] = False
            summary["terminal_service_check_error"] = type(exc).__name__
        audit = audit_directory(dest)
        save(dest / "full-point-accounting.json", audit)
        summary["points"] = [
            {
                "concurrency": row["concurrency"],
                "output_tps_window": row["window_accounting"]["reported_output_tps_window"],
                "output_tps_with_drain": row["full_accounting"]["reported_output_tps"],
                "cache_hit": row["recomputed_token_weighted_cache_hit"],
                "main_ttft_p95_s": (row["official"]["by_tag"] or {}).get("agentx-main", {}).get("ttft_p95"),
                "formal_requests_ok": row["formal"]["requests_ok"],
                "formal_requests_failed": row["formal"]["requests_err"],
                "warmup_requests_failed": row["nonmeasured"]["requests_err"],
            }
            for row in audit["points"]
        ]
        summary["passed"] = (
            audit["passed"] and all(summary["same_contract"].values())
            and summary["same_continuous_usage"] and summary["same_live_service"]
            and [row["concurrency"] for row in summary["points"]] == CONCURRENCY
        )
    save(dest / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return int(not summary["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
