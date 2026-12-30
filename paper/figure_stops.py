"""Paper figure: where wrong answers stop on the chain, in context, from memory, and both.

    python paper/figure_stops.py [MODEL ...]    # writes paper/figures/stops[-MODEL].{pdf,png}

Every question asks for entity j of a chain: the composed question (j = k) and its prefixes
(j = 2..k-1, from scripts/prefixes.py), on the chains of the Wikidata figure, pooled over the
Wikidata figure's three models or the MODELs given. Each answer is placed at the chain entity it
names (column 1-6) or off the chain; in context almost every off-chain answer names an entity of a
decoy chain. Questions whose answer is a year are left out, since a year answer cannot name an
entity of the chain. The diagonal is correct; cells left of it stopped short.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

from figure_conditions import BODY, INK, MUTED, SMALL, TICK, W, rc
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from multihop.grading import clean, forms, normalize

RUN = ROOT / 'runs/wd-20261019-v4-sample'
MODELS = sys.argv[1:] or ['deepseek-v4p1-flash-1017', 'kimi-k3', 'nemotron-3-ultra-nvfp4']
OUT = ROOT / 'paper/figures' / ('stops-' + '-'.join(m.split('-')[0] for m in sys.argv[1:]) if sys.argv[1:] else 'stops')
PANELS = [('In-context', 'context', 'abstract-names-v2/{m}/decoys-16'), ('Memory', 'memory', 'evaluations/{m}'),
          ('In-context + Memory', 'both', 'abstract-real-store/{m}/decoys-16')]
JS = range(2, 7)
COLS = ['1', '2', '3', '4', '5', '6', 'Off']
H = 1.9


def read(path):
    return [json.loads(line) for line in open(path)]


def keys(response):
    text = clean(response)
    return {normalize(text), normalize(re.split(r',|\(', text, maxsplit=1)[0])} - {''}


def counts():
    """Panel -> asked j -> Counter of where answers land."""
    chains = {c['id']: c for c in read(RUN / 'chains.jsonl')}
    records = {e['id']: e for e in read(RUN / 'entities.jsonl')}
    out = {cond: defaultdict(Counter) for _, cond, _ in PANELS}
    for m in MODELS:
        told = {cond: {t['id']: t for t in read(RUN / p.format(m=m) / 'chains.jsonl')}
                for _, cond, p in PANELS if cond != 'memory'}
        for _, cond, path in PANELS:
            prefixes = read(RUN / f'prefixes/{m}/{cond}.jsonl')
            ids = {c['chain'] for c in prefixes}
            whole = [dict(c, prefix=c['k']) for c in read(RUN / path.format(m=m) / 'calls.jsonl')
                     if c.get('hop') is None and c['chain'] in ids]
            for c in prefixes + whole:
                chain, j = chains[c['chain']], c['prefix']
                if isinstance(chain['entities'][j], int):
                    continue
                if cond == 'context':
                    names = [{normalize(str(v))} for v in told['context'][c['chain']]['names']]
                else:
                    names = [set(forms(records[v])) if isinstance(v, str) else {str(v)} for v in chain['entities']]
                ks = keys(c['response'])
                hit = next((i for i, n in enumerate(names) if i > 0 and n & ks), None)
                where = str(j) if c['correct'] else 'Off' if hit is None else str(hit)
                out[cond][j][where] += 1
    return out


def main():
    rc()
    data = counts()
    cmap = LinearSegmentedColormap.from_list('ink', ['#ffffff', '#2a78d6', '#0d3a73'])
    fig, axes = plt.subplots(1, len(PANELS), figsize=(W, H), sharey=True)
    for n, (ax, (title, cond, _)) in enumerate(zip(axes, PANELS)):
        grid = np.array([[data[cond][j][col] for col in COLS] for j in JS], float)
        grid /= grid.sum(axis=1, keepdims=True)
        print(title, [int(sum(data[cond][j].values())) for j in JS])
        for row in grid:
            print('  ', ' '.join(f'{v:5.0%}' for v in row))
        xs = [0, 1, 2, 3, 4, 5, 6.35]          # a gap before the off-chain column
        for r, j in enumerate(JS):
            for x, col, v in zip(xs, COLS, grid[r]):
                ax.add_patch(Rectangle((x - 0.5, r - 0.5), 1, 1, color=cmap(min(v / 0.9, 1.0)), lw=0))
                if v >= 0.05:
                    ax.text(x, r, f'{v * 100:.0f}', ha='center', va='center', fontsize=SMALL - 0.5,
                            color='white' if v > 0.45 else INK)
            ax.add_patch(Rectangle((j - 1 - 0.5, r - 0.5), 1, 1, fill=False, ec=INK, lw=0.7))
        ax.set_xlim(-0.6, 6.95); ax.set_ylim(len(JS) - 0.5, -0.5)
        ax.set_xticks(xs); ax.set_xticklabels(COLS, fontsize=TICK)
        ax.set_yticks(range(len(JS))); ax.set_yticklabels([str(j) for j in JS])
        ax.tick_params(length=0, pad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel('Entity the answer names', labelpad=2)
        ax.text(0, 1.06, 'abc'[n], transform=ax.transAxes, fontsize=BODY, fontweight='bold', color=INK)
        ax.text(0.07, 1.06, title, transform=ax.transAxes, fontsize=BODY, color=INK)
    axes[0].set_ylabel('Asked entity $j$', labelpad=3)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix('.pdf'))
    fig.savefig(OUT.with_suffix('.png'), dpi=300)
    print(OUT.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
