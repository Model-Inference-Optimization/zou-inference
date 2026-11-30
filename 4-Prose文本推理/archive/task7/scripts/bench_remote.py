#!/usr/bin/env python3
"""Run the task7 benchmark profiles in sequence and collect their artifacts."""

import argparse
import json
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

TASK = Path(__file__).resolve().parents[1]
PROFILES = ("synthetic-v1", "prose-v1", "agentx-256k-v1")
ARTIFACTS = (
    "result.json", "requests.jsonl", "report.html", "chart.png",
    "benchmark.json", "config.toml", "runner.json", "runner.log",
)
TERMINAL = {"completed", "failed", "cancelled", "canceled"}


def request(url, token, body=None, timeout=50):
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    return urlopen(Request(url, data=data, headers=headers), timeout=timeout)


def get_json(url, token, body=None):
    with request(url, token, body=body) as response:
        return json.load(response)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def public_copy(value):
    if isinstance(value, dict):
        return {
            key: public_copy(item) for key, item in value.items()
            if key.lower() not in {"api_key", "token", "authorization", "bench_api_token"}
        }
    if isinstance(value, list):
        return [public_copy(item) for item in value]
    return value


def save_artifacts(base, token, directory):
    outcomes = {}
    for name in ARTIFACTS:
        path = directory / name
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            with request(f"{base}/artifacts/{name}", token, timeout=180) as response:
                with temporary.open("wb") as out:
                    shutil.copyfileobj(response, out)
            temporary.replace(path)
            outcomes[name] = path.stat().st_size
        except HTTPError as error:
            # Failed jobs can publish only a subset of their artifacts.
            outcomes[name] = f"HTTP {error.code}"
        except (OSError, URLError) as error:
            outcomes[name] = type(error).__name__
    if "HTTP 404" == outcomes["result.json"]:
        try:
            save_json(directory / "result.json", public_copy(get_json(f"{base}/result", token)))
        except HTTPError as error:
            outcomes["result.json"] = f"HTTP {error.code}"
        except (OSError, URLError) as error:
            outcomes["result.json"] = type(error).__name__
        else:
            outcomes["result.json"] = (directory / "result.json").stat().st_size
    save_json(directory / "artifacts.json", outcomes)
    return outcomes


def wait_for_job(base, token, directory):
    last = None
    while True:
        for attempt in range(6):
            try:
                status = get_json(f"{base}?wait_s=30", token)
                break
            except HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 5:
                    raise
            except OSError:
                if attempt == 5:
                    raise
            time.sleep(5)
        state = status.get("status")
        progress = status.get("progress") or {}
        phase = progress.get("phase")
        load = progress.get("load")
        completed = progress.get("points_completed")
        total = progress.get("points_total")
        latest = (state, phase, load, completed, total)
        save_json(directory / "status.json", public_copy(status))
        if latest != last:
            message = [directory.name, str(state)]
            message.extend(str(part) for part in (phase, load) if part is not None)
            if completed is not None and total is not None:
                message.append(f"{completed}/{total} points")
            print(" ".join(message), flush=True)
            last = latest
        if state in TERMINAL:
            return state
        time.sleep(1)


def select_concurrency(value):
    try:
        points = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated integers") from error
    if len(points) > 8 or len(points) != len(set(points)) or not all(1 <= p <= 256 for p in points):
        raise argparse.ArgumentTypeError("Use one to eight distinct values between 1 and 256")
    return points


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", default=",".join(PROFILES),
                        help="Comma-separated list of profile IDs, in run order")
    parser.add_argument("--concurrency", type=select_concurrency)
    parser.add_argument("--duration", type=float, help="Measurement seconds per point")
    parser.add_argument("--warmup", type=float, help="Time-based warmup seconds per point")
    parser.add_argument("--drain", type=float, help="Drain seconds per point")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--agentx-doc-defaults", action="store_true",
                        help="Use task7's documented 120 s warmup and 600 s measurement for AgentX")
    parser.add_argument("--model-url", help="OpenAI base URL, defaulting to task7's current tunnel")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--out", type=Path, help="Output directory; existing job IDs resume polling")
    parser.add_argument("--plan-only", action="store_true",
                        help="Show resolved parameters from live profiles without submitting")
    return parser.parse_args()


def load_settings(model_url):
    text = (TASK / "评测使用.md").read_text(encoding="utf-8")
    token = re.search(r"^BENCH_API_TOKEN='([^']+)'", text, re.M).group(1)
    base = re.search(r"^export BENCH_URL='([^']+)'", text, re.M).group(1).rstrip("/")
    if model_url is None:
        tunnel = (TASK / "runtime" / "tunnel.log").read_text(encoding="utf-8")
        model_url = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", tunnel, re.I)[-1] + "/v1"
    endpoint = urlsplit(model_url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.username or endpoint.query:
        raise ValueError("Expected an OpenAI base URL with no credentials or query")
    return token, base, model_url.rstrip("/")


def make_payload(profile, model_url, args):
    overrides = {}
    if args.agentx_doc_defaults and profile == "agentx-256k-v1":
        overrides.update(warmup_s=120, duration_s=600, warmup_requests_per_lane=None,
                         warmup_timeout_s=None)
    if args.warmup is not None:
        overrides.update(warmup_s=args.warmup, warmup_requests_per_lane=None,
                         warmup_timeout_s=None)
    for name, value in (("concurrency", args.concurrency), ("duration_s", args.duration),
                        ("drain_s", args.drain), ("seed", args.seed)):
        if value is not None:
            overrides[name] = value
    return {"profile": profile, "url": model_url, "model": args.model, "gpus": 4, **overrides}


def main():
    args = parse_args()
    token, base, model_url = load_settings(args.model_url)
    profiles = get_json(f"{base}/v1/profiles", token)["profiles"]
    available = {profile["id"]: profile for profile in profiles}
    selected = [name.strip() for name in args.profiles.split(",")]
    if any(name not in available for name in selected) or len(selected) != len(set(selected)):
        raise ValueError(f"Use distinct available profiles: {', '.join(available)}")

    plan = {}
    for name in selected:
        profile = available[name]
        payload = make_payload(name, model_url, args)
        plan[name] = {
            "profile_sha256": profile.get("sha256"),
            "submission": payload,
            "effective_parameters": {**profile["parameters"], **payload},
        }
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    key = (TASK / "runtime" / "bench-model-key").read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("Empty model API key")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out or TASK / "results" / f"official-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    plan_path = run_dir / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError(f"Run directory has a different plan: {run_dir}")
    save_json(plan_path, plan)
    print(f"run directory {run_dir}", flush=True)

    failed = False
    for name in selected:
        directory = run_dir / name
        directory.mkdir(exist_ok=True)
        submission_path = directory / "submission.json"
        if submission_path.exists():
            submission = json.loads(submission_path.read_text(encoding="utf-8"))
        else:
            body = {**plan[name]["submission"], "api_key": key}
            submission = get_json(f"{base}/v1/jobs", token, body)
            save_json(submission_path, public_copy(submission))
        job_id = quote(submission["id"], safe="")
        print(f"{name} job {job_id}", flush=True)
        job_url = f"{base}/v1/jobs/{job_id}"
        state = wait_for_job(job_url, token, directory)
        artifacts = save_artifacts(job_url, token, directory)
        result_present = isinstance(artifacts["result.json"], int)
        failed |= state != "completed" or not result_present
    return 2 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except HTTPError as error:
        # Validation responses can echo the submitted credentials.
        print(f"Benchmark API returned HTTP {error.code}", file=sys.stderr)
        raise SystemExit(1)
    except (OSError, ValueError, KeyError, IndexError, AttributeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)

