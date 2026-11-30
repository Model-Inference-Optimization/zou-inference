#!/usr/bin/env python3
"""Render each project's recorded progress as SVG and PNG.

Usage: python tools/render_progress.py [--font /path/to/CJK-font.ttf]
Requires matplotlib; run from a checkout with docs/progress.json present.
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime
import json
from pathlib import Path
import warnings

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ('1-单流推理', '2-高并发推理', '3-Synthetic吞吐优化', '4-Prose文本推理', '5-AgentX长上下文推理')


def render(path, font_path=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from matplotlib.lines import Line2D
    from PIL import Image
    data = json.loads(path.read_text())
    points = data['points']
    if font_path:
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        names = {f.name for f in font_manager.fontManager.ttflist}
        family = next((n for n in ['Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'Microsoft YaHei', 'Arial Unicode MS'] if n in names), None)
        if family is None:
            raise RuntimeError('Use --font with a Chinese font')
    plt.rcParams.update({'font.family': family, 'axes.unicode_minus': False, 'svg.fonttype': 'path',
                         'font.size': 11, 'axes.edgecolor': '#c8d0d9', 'axes.labelcolor': '#46515e',
                         'xtick.color': '#46515e', 'ytick.color': '#46515e'})
    def number(value):
        return format(Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP), ',.2f')
    fg, muted, blue, orange = '#172b3b', '#586b7b', '#2463a6', '#a65e16'
    fig = plt.figure(figsize=(16, 9.2), dpi=150, facecolor='white')
    fig.text(.065, .945, data['title'] + '  /  优化进展', fontsize=24, weight=600, color=fg)
    fig.text(.065, .897, 'DeepSeek-V4-Flash-0731 · 4 × RTX PRO 6000 Blackwell 96GB', fontsize=12, color=muted)
    fig.text(.065, .861, data['subtitle'], fontsize=12, color=muted)
    score = max(p['output_tps'] for p in points)
    fig.text(.94, .936, number(score), ha='right', color=blue, fontsize=30, weight=600)
    fig.text(.94, .898, data['metric'] + ' · tok/s', ha='right', color=muted, fontsize=11)
    ax = fig.add_axes([.085, .29, .865, .505])
    x = list(range(len(points)))
    y = [p['output_tps'] for p in points]
    peak = max(y)
    ax.set_xlim(-.45, len(points) - .55)
    ax.set_ylim(0, peak * 1.67)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='y', color='#e8edf2', linewidth=.7, zorder=0)
    ax.tick_params(axis='both', length=0, pad=9)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f'{n:,.0f}'))
    ax.set_ylabel('输出吞吐 / tok/s', labelpad=15, fontsize=11)
    ax.plot(x, y, color=blue, lw=2.5, marker='o', ms=8, mec='white', mew=1.8, zorder=4)
    if data.get('secondary_metric'):
        second = [p['complete_tps'] for p in points]
        ax.plot(x, second, color=orange, lw=1.8, ls='--', marker='s', ms=5, mfc='white', zorder=3)
        legend = [Line2D([0], [0], color=blue, lw=2.5, marker='o', label=data['metric']),
                  Line2D([0], [0], color=orange, lw=1.8, ls='--', marker='s', label=data['secondary_metric'])]
        fig.legend(handles=legend, loc='lower left', bbox_to_anchor=(.075, .163), frameon=False,
                   ncol=2, fontsize=11)
    labels=[]
    annotation_boxes=[]
    for i, p in enumerate(points):
        t = datetime.fromisoformat(p['time'])
        label = t.strftime('%m/%d') if p.get('time_precision') == 'day' else t.strftime('%m/%d\n%H:%M')
        labels.append(label)
        for j, sample in enumerate(p.get('samples', [])):
            jitter = (j - (len(p['samples']) - 1) / 2) * .022
            ax.scatter(i+jitter, sample, s=21, color=blue, alpha=.27, zorder=3)
        ax.annotate(number(y[i]), (i, y[i]), xytext=(0, -24), textcoords='offset points',
                    ha='center', va='top', fontsize=12, color=blue, weight=600, zorder=6)
        # Two annotation rows keep nearby milestones readable on GitHub.
        level = peak * (1.48 if i % 2 == 0 else 1.22)
        text = p['configuration'] + '\n' + p['mechanism']
        a = ax.annotate(text, xy=(i, y[i] + peak*.022), xytext=(i, level),
                        textcoords='data', ha='center', va='center', fontsize=10.5,
                        color=fg, linespacing=1.65, bbox=dict(boxstyle='round,pad=.6',
                        facecolor='#f4f7fa', edgecolor='#dce4ec', linewidth=.8),
                        arrowprops=dict(arrowstyle='-', color='#98acbf', lw=.9,
                                        shrinkA=8, shrinkB=7), zorder=5)
        annotation_boxes.append(a)
    ax.set_xticks(x, labels)
    fig.text(.94, .213, '实验阶段 · 日期 / 时间（UTC+8）', ha='right', color=muted, fontsize=10)
    fig.text(.065, .105, data['footer'], fontsize=10.3, color=muted)
    fig.text(.065, .063, '数据：docs/progress.json   ·   阶段记录与配置见 README', fontsize=10.3, color=muted)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig.canvas.draw()
        glyph = [str(w.message) for w in caught if 'missing from' in str(w.message)]
    if glyph:
        raise RuntimeError('Missing glyph: ' + glyph[0])
    renderer=fig.canvas.get_renderer()
    width,height=fig.bbox.width,fig.bbox.height
    boxes=[]
    for a in annotation_boxes:
        box=a.get_bbox_patch().get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height:
            raise RuntimeError('Annotation cropped: '+a.get_text())
        boxes.append(box)
    for i,box in enumerate(boxes):
        for other in boxes[i+1:]:
            if box.overlaps(other):raise RuntimeError('Configuration labels overlap')
    for text in fig.texts:
        box=text.get_window_extent(renderer)
        if box.x0 < 0 or box.x1 > width or box.y0 < 0 or box.y1 > height:
            raise RuntimeError('Figure text cropped: '+text.get_text())
    dest=path.with_name('progress')
    fig.savefig(dest.with_suffix('.png'), dpi=150, facecolor='white', metadata={'Software':'matplotlib'})
    fig.savefig(dest.with_suffix('.svg'), facecolor='white', metadata={'Date':None})
    Image.open(dest.with_suffix('.png')).convert('L').save('/tmp/'+path.parents[1].name+'-progress-gray.png')
    plt.close(fig)
    return {'project':path.parents[1].name,'milestones':len(points),'missing_glyphs':0,
            'overlapping_configuration_labels':0,'cropped_labels':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',type=Path)
    args=parser.parse_args()
    result=[render(ROOT/project/'docs/progress.json',args.font) for project in PROJECTS]
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
