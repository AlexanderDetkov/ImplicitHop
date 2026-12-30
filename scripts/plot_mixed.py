"""Memory only, prompt only, half prompt + half memory, prompt + memory (real names), on the same chains.

python plot_mixed.py RUN DECOYS OUT.png MODEL
Same chains: usable for the model, k >= 2, with enough real decoys, read in every prompt condition.
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, decoys, out, model = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
# categorical slots 1-4 (orange one step darker), validated all-pairs; marker shape as secondary encoding
conditions = [('memory only', '#d95926', 'o', 'evaluations/{m}'),
              ('prompt only (invented names)', '#2a78d6', 's', 'abstract/{m}/decoys-{n}'),
              ('half prompt (invented names), half memory', '#eda100', 'D', 'mixed/{m}/decoys-{n}'),
              ('prompt + memory (real names)', '#1baf7a', '^', 'abstract-real-store/{m}/decoys-{n}')]
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(2, 7)


def composed(path):
    return {c['chain']: c for c in map(json.loads, open(path)) if c.get('hop') is None}


calls = [composed(f"{run}/{p.format(m=model, n=decoys)}/calls.jsonl") for *_, p in conditions]
ids = [i for i in calls[3] if i in calls[2] and all(c[i]['read'] for c in calls[1:])]
k = {i: calls[0][i]['k'] for i in ids}
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200)
for (label, color, marker, _), cs, dx in zip(conditions, calls, offsets(4, 0.3)):
    stats = [(sum(cs[i]['correct'] for i in ids if k[i] == kk), sum(k[i] == kk for i in ids)) for kk in ks]
    print(label, [f'{h}/{n}={h / n:.2f}' for h, n in stats])
    xs = [kk + dx for kk in ks]
    for x, (h, n) in zip(xs, stats):
        ax.plot([x, x], wilson(h, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
    ax.plot(xs, [h / n for h, n in stats], color=color, lw=2, marker=marker, ms=7, mfc=color, mec=surface, mew=1.5,
            label=label, zorder=3, solid_joinstyle='round', solid_capstyle='round')
counts = [sum(k[i] == kk for i in ids) for kk in ks]
ax.set_facecolor(surface); fig.patch.set_facecolor(surface)
ax.set_xticks(list(ks)); ax.set_xlim(1.55, 6.45); ax.set_ylim(-0.02, 1.04)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('k (hops in the chain)', color=ink); ax.set_ylabel('accuracy', color=ink)
ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='lower center', ncol=2, fontsize=9.5, labelcolor=ink)
fig.suptitle(f'Where the facts are: memory, prompt, or half of each ({model}, {decoys} decoys)',
             x=0.01, ha='left', color=ink, fontsize=12, y=0.985)
fig.text(0.01, 0.925, 'Same chains in every condition: usable, read in every prompt condition; chains per k: '
         + ', '.join(map(str, counts)) + '; bars: 95% intervals', color=muted, fontsize=8.5, ha='left')
fig.text(0.01, 0.895, 'Half: the first k // 2 facts in the prompt (invented names up to a real entity), the rest recalled',
         color=muted, fontsize=8.5, ha='left')
fig.tight_layout(rect=(0, 0.1, 1, 0.89)); fig.savefig(out, facecolor=surface)
print(out)
