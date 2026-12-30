"""Paper figure: graphBench accuracy by hops, one panel per task; one line per model.

    python paper/figure_graphbench.py [GRAPHBENCH]    # writes paper/figures/graphbench.{pdf,png}

GRAPHBENCH is a clone of github.com/dashielkarish/graphBench (default ~/graphBench). Its 15-model
sweep: a random graph of 50-60 nodes in the prompt as an edge list, and for each k four tasks about
the nodes exactly k hops from a start node (75 questions per task and k, the same for every model;
reasoning off). The three models of the Wikidata figure are drawn in its colors, with 95% Wilson
intervals; the other twelve are thin grey lines. Hops count edges, as they count facts in the
Wikidata chains: k = 1 is one edge read straight from the prompt, and "exactly k hops" rules out
shorter routes as the chains' shortcut rule does. k = 0 asks about the whole node set, not a hop, so
it is left out. Verify is half yes, half no; the dashed line is its chance level.
"""
import json
from pathlib import Path
import sys

from figure_conditions import BODY, DODGE, GRID, H, INK, MUTED, SMALL, W, rc, wilson
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GRAPHBENCH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'graphBench'
RUNS = ['2026-07-27_model-sweep-8x1200', '2026-07-28_depth-spread-6x1200', '2026-07-28_wave3-5x1200']
OUT = ROOT / 'paper/figures/graphbench'
KS = range(1, 4)
TASKS = [('verify', 'Verify'), ('count', 'Count'), ('name_one', 'Name one'), ('enumerate', 'Enumerate')]
MODELS = [('deepseek-v4-flash', 'DeepSeek V4 Flash', '#2a78d6', 'o'),
          ('kimi-k3', 'Kimi K3', '#d95926', 's'),
          ('nemotron-3-ultra-nvfp4', 'Nemotron 3 Ultra', '#1baf7a', '^')]
OTHER = '#c9c8c4'


def results():
    """Model -> (task, k) -> (correct, asked)."""
    out = {}
    for path in sorted(p for run in RUNS for p in (GRAPHBENCH / 'runs' / run / 'data/results').glob('*.jsonl')):
        rows = [json.loads(line) for line in open(path)]
        cells = out.setdefault(rows[0]['model'], {})
        for r in rows:
            h, n = cells.get((r['operation'], r['k']), (0, 0))
            cells[(r['operation'], r['k'])] = (h + r['correct'], n + 1)
    return out


def main():
    rc()
    acc = results()
    print(len(acc), 'models')
    fig, axes = plt.subplots(1, len(TASKS), figsize=(W, H), sharey=True)
    for ax, (task, _) in zip(axes, TASKS):
        for model, cells in acc.items():
            if model not in [m for m, *_ in MODELS]:
                ax.plot(list(KS), [cells[(task, k)][0] / cells[(task, k)][1] for k in KS], color=OTHER, lw=0.6,
                        zorder=1)
        for j, (model, label, color, marker) in enumerate(MODELS):
            stats = [acc[model][(task, k)] for k in KS]
            print(f'  {task:10s} {label:18s}', ' '.join(f'{h}/{n}' for h, n in stats))
            xs = [k + (j - 1) * DODGE for k in KS]
            for x, (h, n) in zip(xs, stats):
                ax.plot([x, x], wilson(h, n), color=color, lw=0.8, solid_capstyle='butt', zorder=2)
            ax.plot(xs, [h / n for h, n in stats], color=color, lw=1.1, marker=marker, ms=3.2, mec='white',
                    mew=0.5, label=label, zorder=3)
    for n, (ax, (task, title)) in enumerate(zip(axes, TASKS)):
        ax.text(0, 1.06, 'abcd'[n], transform=ax.transAxes, fontsize=BODY, fontweight='bold', color=INK)
        ax.text(0.09, 1.06, title, transform=ax.transAxes, fontsize=BODY, color=INK)
        if task == 'verify':
            ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
            ax.text(0.65, 0.5 - 0.025, 'chance', fontsize=SMALL, color=MUTED, ha='left', va='top')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.7, pad=2)
        ax.set_xticks(list(KS)); ax.set_xlim(0.6, 3.4)
        ax.set_ylim(0, 1.04); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(['0', '25', '50', '75', '100'])
        ax.set_xlabel('Hops $k$', labelpad=2)
    axes[0].set_ylabel('Accuracy (%)', labelpad=3)
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(Line2D([], [], color=OTHER, lw=1.0))   # thicker than the lines, so the short key reads
    labels.append('Other models')
    axes[1].legend(handles, labels, frameon=False, fontsize=SMALL + 0.5, loc='upper right', handlelength=1.6, borderaxespad=0.2,
                    labelspacing=0.3)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix('.pdf'))
    fig.savefig(OUT.with_suffix('.png'), dpi=300)
    print(OUT.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
