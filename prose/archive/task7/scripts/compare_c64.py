#!/usr/bin/env python3
"""Render a matched comparison of official task7 C64 runs."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

from report_baseline import PROFILES, fmt

TASK = Path(__file__).resolve().parents[1]
C64 = "concurrency=64"
DEFAULT_BASELINE = TASK / "results/baseline-v034/c64-control"
DEFAULT_CANDIDATES = (
    ("DSpark K4", TASK / "results/dspark-k4/c64-r1"),
    ("b12x", TASK / "results/b12x/c64-r1"),
)
MATCH_FIELDS = ("profile_sha256", "runner_sha256", "assets_sha256", "parameters")
SPEC_COUNTERS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)
PROCESS_START = "process_start_time_seconds"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_point(directory, load=C64):
    status = load_json(directory / "status.json")
    result = load_json(directory / "result.json")
    state = (status or {}).get("status", "待生成") if result is None else "已完成"
    if status and status["status"] != "completed":
        return result, None, status["status"]
    if result is None:
        if state == "completed":
            state = "等待结果文件"
        return result, None, state
    point = next((p for p in result["points"] if p["load"] == load), None)
    if point is None:
        return result, None, f"缺少 {load} 测量点"
    return result, point, ("已完成" if result["valid"] else "评测标记无效")


def differences(control, candidate):
    names = []
    for field in MATCH_FIELDS:
        before, after = (doc["benchmark"].get(field) for doc in (control, candidate))
        if field == "parameters":
            names.extend(
                name for name in sorted(before.keys() | after.keys())
                if name not in before or name not in after or before[name] != after[name]
            )
        elif before is None or before != after:
            names.append(field)
    for field in ("model", "gpus"):
        before, after = (doc["request"].get(field) for doc in (control, candidate))
        if before is None or before != after:
            names.append(field)
    return names


def count_warmup_errors(directory):
    path = directory / "requests.jsonl"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        return Counter(
            row.get("error_kind") or "unknown"
            for row in map(json.loads, stream)
            if row["point"] == C64 and not row["measured"] and row.get("err")
        )


def metric_samples(path):
    metrics = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        series = line.split("{", 1)[0].split(maxsplit=1)
        if not series or series[0] not in (*SPEC_COUNTERS, PROCESS_START):
            continue
        sample, value = line.rsplit(maxsplit=1)
        metrics[sample] = float(value)
    return metrics


def speculation(run):
    before = run / "metrics-before.txt"
    after = run / "metrics-after.txt"
    if not before.is_file() or not after.is_file():
        return None
    a, b = metric_samples(before), metric_samples(after)
    series = {key for key in a.keys() | b.keys() if key != PROCESS_START}
    if not series:
        return None
    if PROCESS_START not in a or a[PROCESS_START] != b.get(PROCESS_START):
        return "进程启动时间缺失或变化，接受率缺测"
    if any(
        k not in a or k not in b or not math.isfinite(a[k])
        or not math.isfinite(b[k]) or b[k] < a[k] for k in series
    ):
        return "计数器缺失或重置，接受率缺测"
    deltas = Counter()
    for key in series:
        name = key.split("{", 1)[0]
        deltas[name] += b[key] - a[key]
    if not all(name in deltas for name in SPEC_COUNTERS):
        return "计数器缺失，接受率缺测"
    drafts, proposed, accepted = (deltas[name] for name in SPEC_COUNTERS)
    if not drafts or not proposed:
        return "快照区间内草稿数为零，接受率缺测"
    if accepted > proposed:
        return "接受 token 数超过草稿 token 数，接受率缺测"
    return (
        f"接受 {accepted:,.0f} / {proposed:,.0f} 个草稿 token（{accepted / proposed:.1%}），"
        f"草稿 {drafts:,.0f} 次，含 bonus token 的平均接受长度 {1 + accepted / drafts:.2f}"
    )


def artifact_link(directory, output_dir):
    path = directory / "result.json"
    if not path.is_file():
        path = directory / "status.json"
    if not path.is_file():
        return "—"
    target = os.path.relpath(path, output_dir)
    return f"[{path.name}](<{target}>)"


def result_row(label, point, directory, output_dir, throughput_delta):
    agg, dist = point["agg"], point["dist"]
    ttft = dist.get("ttft", {})
    warmup_errors = count_warmup_errors(directory)
    row = [
        label,
        fmt(agg.get("output_tps")),
        throughput_delta,
        fmt(agg.get("output_tps_window")),
        f"{fmt(ttft.get('mean'), 2)} / {fmt(ttft.get('p', {}).get('p95'), 2)}",
        fmt(dist.get("tpot", {}).get("mean"), 2, 1000),
        fmt(dist.get("isl", {}).get("mean"), 0),
        fmt(dist.get("osl", {}).get("mean"), 0),
        fmt(agg.get("avg_concurrency"), 2),
        f"{point['requests_ok']} / {point['requests_err']}",
        "—" if warmup_errors is None else str(sum(warmup_errors.values())),
        artifact_link(directory, output_dir),
    ]
    return "| " + " | ".join(row) + " |", warmup_errors


def render(baseline, candidates, profiles, output_dir):
    runs = [("基线对照", baseline), *candidates]
    lines = [
        "# C64 候选对照",
        "",
        "端到端 output tok/s 取官方 `agg.output_tps`，覆盖 prefill 至请求结束。窗口吞吐按官方字段填写，"
        "— 表示缺测或缺少可比的对照。相对变化要求正式评测有效，且 profile、runner、素材、"
        "评测生效参数、模型名与 GPU 数一致。",
    ]
    for slug, profile_name, target in PROFILES:
        if slug not in profiles:
            continue
        control, control_point, _ = read_point(baseline / slug)
        lines.extend([
            "",
            f"## {profile_name} · 目标 {target:,} tok/s",
            "",
            "| 方案 | 端到端 output tok/s | 对照变化 | 窗口 output tok/s | TTFT 均值 / P95 (s) | "
            "TPOT 均值 (ms) | 平均 ISL | 平均 OSL | 平均并发 | 正式成功 / 失败 | 预热失败 | 产物 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        notes = []
        for index, (name, run) in enumerate(runs):
            directory = run / slug
            result, point, state = read_point(directory)
            if point is None:
                cells = [f"{name}（{state}）"] + ["—"] * 10 + [artifact_link(directory, output_dir)]
                lines.append("| " + " | ".join(cells) + " |")
                continue
            change = "—"
            if index and control_point and control["valid"] and result["valid"]:
                changed = differences(control, result)
                control_tps = control_point["agg"].get("output_tps")
                candidate_tps = point["agg"].get("output_tps")
                if changed:
                    notes.append(f"{name} 的对照参数有差异（{', '.join(changed)}）。")
                elif control_tps and candidate_tps is not None:
                    change = f"{candidate_tps / control_tps - 1:+.1%}"
            label = name if result["valid"] else f"{name}（{state}）"
            line, warmup_errors = result_row(label, point, directory, output_dir, change)
            lines.append(line)
            for kind, errors in (("正式", point.get("errors_by_kind")), ("预热", warmup_errors)):
                if errors:
                    breakdown = "、".join(f"`{key}` × {value}" for key, value in sorted(errors.items()))
                    notes.append(f"{name} {kind}失败分布为 {breakdown}。")
        if notes:
            lines.extend(["", *(f"- {note}" for note in notes)])
    spec_notes = []
    for name, run in candidates:
        summary = speculation(run)
        if summary:
            spec_notes.append(f"- {name} 在该轮前后快照区间内{summary}。")
    if spec_notes:
        lines.extend([
            "",
            "## Speculative decoding",
            "",
            "计数器取同一服务进程的终值减起值，范围为该轮快照之间的全部负载，包含预热。",
            "",
            *spec_notes,
        ])
    return "\n".join(lines) + "\n"


def candidate_arg(value):
    name, sep, path = value.partition("=")
    if not sep or not name or not path or "|" in name:
        raise argparse.ArgumentTypeError("Use NAME=PATH")
    return name, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--candidate", type=candidate_arg, action="append", metavar="NAME=PATH")
    parser.add_argument("--profiles", nargs="+", choices=tuple(slug for slug, _, _ in PROFILES),
                        default=("synthetic-v1", "prose-v1"))
    parser.add_argument("--out", type=Path, help="Write the Markdown report to this path")
    args = parser.parse_args()
    output_dir = args.out.resolve().parent if args.out else Path.cwd()
    report = render(args.baseline, args.candidate or DEFAULT_CANDIDATES, args.profiles, output_dir)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)


if __name__ == "__main__":
    main()
