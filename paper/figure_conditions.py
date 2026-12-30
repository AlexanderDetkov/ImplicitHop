"""Paper figure: composition accuracy by chain length, in context, from memory, and both; one line per model.

    python paper/figure_conditions.py            # writes paper/figures/wikidata.{pdf,png}

Panels: (a) the facts in the prompt under invented names, (b) nothing in the prompt, (c) the facts in
the prompt under their real names. 16 decoy chains in both prompts. Each model is drawn on the same
chains in all three panels: every fact answered alone from memory and in both prompts, with enough
real decoys. Bars are 95% Wilson intervals; the dashed line is chance among the 17 chains of a prompt.
Type and frame follow the world-models paper (ICLR text width, Arial, thin axes).
"""
from glob import glob
import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ci import wilson

RUN = ROOT / 'runs/wd-20261019-v4-sample'
OUT = ROOT / 'paper/figures/wikidata'
DECOYS = 16
KS = range(2, 7)
PANELS = [('In-context', f'abstract-names-v2/{{m}}/decoys-{DECOYS}'),
          ('Memory', 'evaluations/{m}'),
          ('In-context + Memory', f'abstract-real-store/{{m}}/decoys-{DECOYS}')]
MODELS = [('deepseek-v4p1-flash-1017', 'DeepSeek V4.1 Flash', '#2a78d6', 'o'),
          ('kimi-k3', 'Kimi K3', '#d95926', 's'),
          ('nemotron-3-ultra-nvfp4', 'Nemotron 3 Ultra', '#1baf7a', '^')]

W, H = 5.5, 1.75                        # ICLR text width; inches
BODY, PLOT, TICK, SMALL = 8.0, 6.5, 6.0, 5.5
INK, MUTED, GRID = '#1a1a1a', '#8a8986', '#e5e5e2'
DODGE = 0.11                            # x offset between models, so their bars don't overlap


def rc():
    logging.getLogger('fontTools').setLevel(logging.ERROR)
    for path in glob('/usr/local/share/fonts/truetype/msttcorefonts/Arial*.TTF'):
        fm.fontManager.addfont(path)
    names = {f.name for f in fm.fontManager.ttflist}
    font = next(n for n in ('Arial', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans') if n in names)
    plt.rcParams.update({'font.family': font, 'font.size': BODY, 'axes.labelsize': PLOT, 'xtick.labelsize': TICK,
                         'ytick.labelsize': TICK, 'axes.linewidth': 0.7, 'axes.edgecolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'mathtext.fontset': 'cm', 'pdf.fonttype': 42})


def composed(path):
    return {c['chain']: c for c in map(json.loads, open(path)) if c.get('hop') is None}


def main():
    rc()
    fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True)
    for j, model in enumerate(MODELS):
        slug, label, color, marker = model
        calls = [composed(RUN / p.format(m=slug) / 'calls.jsonl') for _, p in PANELS]
        ids = [i for i in calls[2] if calls[2][i]['read'] and calls[0][i]['read'] and calls[0][i]['k'] in KS]
        k = {i: calls[0][i]['k'] for i in ids}
        print(label, 'chains per k:', [sum(k[i] == kk for i in ids) for kk in KS])
        for ax, (title, _), cs in zip(axes, PANELS, calls):
            stats = [(sum(cs[i]['correct'] for i in ids if k[i] == kk), sum(k[i] == kk for i in ids)) for kk in KS]
            print(f'  {title:20s}', ' '.join(f'{h}/{n}' for h, n in stats))
            xs = [kk + (j - 1) * DODGE for kk in KS]
            for x, (h, n) in zip(xs, stats):
                ax.plot([x, x], wilson(h, n), color=color, lw=0.8, solid_capstyle='butt', zorder=2)
            ax.plot(xs, [h / n for h, n in stats], color=color, lw=1.1, marker=marker, ms=3.2, mec='white',
                    mew=0.5, label=label, zorder=3)
    for n, (ax, (title, _)) in enumerate(zip(axes, PANELS)):
        ax.text(0, 1.06, 'abc'[n], transform=ax.transAxes, fontsize=BODY, fontweight='bold', color=INK)
        ax.text(0.07, 1.06, title, transform=ax.transAxes, fontsize=BODY, color=INK)
        if title != 'Memory':
            ax.axhline(1 / (DECOYS + 1), color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
            ax.text(1.65, 1 / (DECOYS + 1) + 0.025, 'chance', fontsize=SMALL, color=MUTED, ha='left', va='bottom')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.7, pad=2)
        ax.set_xticks(list(KS)); ax.set_xlim(1.6, 6.4)
        ax.set_ylim(0, 1.04);ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(['0', '25', '50', '75', '100'])
        ax.set_xlabel('Hops $k$', labelpad=2)
    axes[0].set_ylabel('Accuracy (%)', labelpad=3)
    axes[1].legend(frameon=False, fontsize=SMALL + 0.5, loc='upper right', handlelength=1.6, borderaxespad=0.2,
                   labelspacing=0.3)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix('.pdf'))
    fig.savefig(OUT.with_suffix('.png'), dpi=300)
    print(OUT.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
