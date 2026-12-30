"""Per model: from memory, in context with invented names, in context with real names, on the same chains.

python plot_real.py RUN DECOYS OUT.png MODEL [MODEL ...]
Same chains: usable for the model, read in both in-context versions, with enough real decoys.
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, decoys, out, models = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
conditions = [('memory only', '#eb6834'), ('prompt only (invented names)', '#2a78d6'), ('prompt + memory (real names)', '#1baf7a')]
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(1, 7)


def composed(path):
    return {c['chain']: c for c in map(json.loads, open(path)) if c.get('hop') is None}


plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.8), dpi=200, sharey=True, squeeze=False)
for ax, model in zip(axes[0], models):
    memory = composed(f'{run}/evaluations/{model}/calls.jsonl')
    invented = composed(f'{run}/abstract/{model}/decoys-{decoys}/calls.jsonl')
    real = composed(f'{run}/abstract-real-store/{model}/decoys-{decoys}/calls.jsonl')
    ids = [i for i in real if real[i]['read'] and invented[i]['read']]
    for (label, color), calls, dx in zip(conditions, (memory, invented, real), offsets(3, 0.24)):
        stats = []
        for k in ks:
            hits = [calls[i]['correct'] for i in ids if memory[i]['k'] == k]
            stats.append((sum(hits), len(hits)))
        xs = [k + dx for k in ks]
        for x, (h, n) in zip(xs, stats):
            ax.plot([x, x], wilson(h, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
        ax.plot(xs, [h / n for h, n in stats], color=color, lw=2, marker='o', ms=6, mfc=color, mec=surface, mew=1.5,
                label=label, zorder=3, solid_joinstyle='round', solid_capstyle='round')
    counts = [sum(memory[i]['k'] == k for i in ids) for k in ks]
    ax.set_title(model, loc='left', color=ink, fontsize=11.5, pad=20)
    ax.text(0, 1.015, 'chains per k: ' + ', '.join(map(str, counts)), transform=ax.transAxes, color=muted, fontsize=8.5, va='bottom', ha='left')
    ax.set_facecolor(surface)
    ax.set_xticks(list(ks)); ax.set_xlim(0.55, 6.45); ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('k (hops in the chain)', color=ink)
    ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
axes[0][0].set_ylabel('accuracy', color=ink)
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc='lower center', ncol=3, fontsize=10, labelcolor=ink)
fig.patch.set_facecolor(surface)
fig.suptitle(f'Composing k known facts: memory only, prompt only, and prompt + memory ({decoys} decoys)',
             x=0.01, ha='left', color=ink, fontsize=12.5, y=0.985)
fig.text(0.01, 0.915, 'Same chains in all three conditions per model (usable, read in both prompt versions, with enough real decoys); '
         'random 200 chains per k; bars: 95% intervals', color=muted, fontsize=9, ha='left')
fig.tight_layout(rect=(0, 0.07, 1, 0.92)); fig.savefig(out, facecolor=surface)
print(out)
