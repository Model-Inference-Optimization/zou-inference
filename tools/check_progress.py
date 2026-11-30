#!/usr/bin/env python3
"""Recalculate README progress points from the published measurement files."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ('1-单流推理', '2-高并发推理', '3-Synthetic吞吐优化', '4-Prose文本推理', '5-AgentX长上下文推理')


def same(observed, expected):
    if not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f'Progress value differs: {observed} vs {expected}')


def source(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Missing measurement: ' + relative)
    return path


def main():
    checked = 0
    for index, project in enumerate(PROJECTS):
        root = ROOT / project
        data = json.loads((root / 'docs/progress.json').read_text())
        times = [datetime.fromisoformat(point['time']) for point in data['points']]
        if times != sorted(times) or len(set(times)) != len(times):
            raise ValueError('Milestones must be in time order: ' + project)
        for point in data['points']:
            paths = [source(root, relative) for relative in point['sources']]
            values = []
            complete = []
            if index == 0:
                if point.get('run_label'):
                    rows = json.loads(paths[0].read_text())['rows']
                    values = [float(row['out_tps']) for row in rows if row['label'] == point['run_label']]
                else:
                    values = [float(row['output_tps']) for row in csv.DictReader(paths[0].open())]
                if sorted(values) != sorted(point['samples']):
                    raise ValueError('Single-stream rounds differ')
                same(statistics.median(values), point['output_tps'])
            elif index == 1:
                summary = json.loads(paths[0].read_text())
                same(summary['aggregate_output_tokens_per_second'], point['output_tps'])
                same(summary['successful_completion_tokens'] / summary['formal_wall_seconds'], point['output_tps'])
                if summary['successful_requests'] != point['formal_success']:
                    raise ValueError('C128 request count differs')
            else:
                for path in paths:
                    result = json.loads(path.read_text())
                    record, = [row for row in result['points'] if row['load'] == 'concurrency=64']
                    key = point.get('metric_key', 'output_tps' if index == 3 else 'output_tps_window')
                    values.append(record['agg'][key])
                    complete.append(record['agg']['output_tps'])
                same(statistics.mean(values), point['output_tps'])
                if 'complete_tps' in point:
                    same(statistics.mean(complete), point['complete_tps'])
                if 'samples' in point:
                    if values != point['samples']:
                        raise ValueError('Window samples differ')
            checked += 1
        image = root / 'docs/progress.svg'
        tree = ET.parse(image)
        if not tree.getroot().tag.endswith('svg') or image.stat().st_size < 1000:
            raise ValueError('Missing SVG figure: ' + project)
        if 'docs/progress.svg' not in (root / 'README.md').read_text():
            raise ValueError('README figure missing: ' + project)
    print(json.dumps({'passed': True, 'projects': len(PROJECTS), 'milestones_recalculated': checked}, indent=2))


if __name__ == '__main__':
    main()
