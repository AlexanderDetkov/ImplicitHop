"""One model: from memory, in context (invented names), in context + memory (real names), on the same chains.

python plot_conditions.py RUN DECOYS OUT.png MODEL
Same chains: usable for the model, k >= 2, read in both in-context versions, with enough real decoys.
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, decoys, out, model = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
# same colors and markers as plot_mixed.py, validated all-pairs; marker shape as secondary encoding
conditions = [('memory', '#d95926', 'o', 'evaluations/{m}'),
              ('in-context', '#2a78d6', 's', 'abstract/{m}/decoys-{n}'),
              ('in-context + memory', '#1baf7a', '^', 'abstract-real-store/{m}/decoys-{n}')]
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(2, 7)


def composed(path):
    return {c['chain']: c for c in map(json.loads, open(path)) if c.get('hop') is None}


calls = [composed(f"{run}/{p.format(m=model, n=decoys)}/calls.jsonl") for *_, p in conditions]
ids = [i for i in calls[2] if calls[2][i]['read'] and calls[1][i]['read'] and calls[0][i]['k'] in ks]
k = {i: calls[0][i]['k'] for i in ids}
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
for (label, color, marker, _), cs, dx in zip(conditions, calls, offsets(3, 0.24)):
    stats = [(sum(cs[i]['correct'] for i in ids if k[i] == kk), sum(k[i] == kk for i in ids)) for kk in ks]
    print(label, [f'{h}/{n}={h / n:.2f}' for h, n in stats])
    xs = [kk + dx for kk in ks]
    for x, (h, n) in zip(xs, stats):
        ax.plot([x, x], wilson(h, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
    ax.plot(xs, [h / n for h, n in stats], color=color, lw=2, marker=marker, ms=7, mfc=color, mec=surface, mew=1.5,
            label=label, zorder=3, solid_joinstyle='round', solid_capstyle='round')
    ax.annotate(label, (xs[-1], stats[-1][0] / stats[-1][1]), xytext=(12, 0), textcoords='offset points',
                va='center', color=ink, fontsize=9.5)
counts = [sum(k[i] == kk for i in ids) for kk in ks]
ax.set_facecolor(surface); fig.patch.set_facecolor(surface)
ax.set_xticks(list(ks)); ax.set_xlim(1.7, 7.6); ax.set_ylim(-0.02, 1.04)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('k (hops in the chain)', color=ink); ax.set_ylabel('accuracy', color=ink)
ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(base); ax.spines['bottom'].set_bounds(1.7, 6.3); ax.tick_params(colors=muted, length=0)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='lower center', ncol=3, fontsize=9.5, labelcolor=ink)
fig.suptitle(f'{model}, {decoys} decoys', x=0.02, ha='left', color=ink, fontsize=12, y=0.975)
fig.text(0.02, 0.905, 'Same chains in every condition; chains per k: ' + ', '.join(map(str, counts))
         + '; bars: 95% intervals', color=muted, fontsize=8.5, ha='left')
fig.tight_layout(rect=(0, 0.07, 1, 0.9)); fig.savefig(out, facecolor=surface)
print(out)
