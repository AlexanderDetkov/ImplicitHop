"""Accuracy by k per model, from memory and in context; python plot_models.py RUN DECOYS OUT.png MODEL [MODEL ...]"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, decoys, out, models = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
colors = ['#2a78d6', '#eb6834', '#1baf7a']  # categorical slots 1-3: validated all-pairs
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(1, 7)


def accuracy(calls, k):
    xs = [c['correct'] for c in calls if c['k'] == k]
    return (sum(xs) / len(xs) if xs else float('nan')), sum(xs), len(xs)


plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=200, sharey=True)
fig.patch.set_facecolor(surface)
for model, color, dx in zip(models, colors, offsets(len(models), 0.24)):
    memory = list(map(json.loads, open(f'{run}/evaluations/{model}/calls.jsonl')))
    context = [c for c in map(json.loads, open(f'{run}/abstract/{model}/decoys-{decoys}/calls.jsonl'))
               if c['hop'] is None and c['read']]
    for ax, calls in zip(axes, (memory, context)):
        stats = [accuracy(calls, k) for k in ks]
        xs = [k + dx for k in ks]
        for x, (_, hits, n) in zip(xs, stats):
            ax.plot([x, x], wilson(hits, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
        ax.plot(xs, [y for y, _, _ in stats], color=color, lw=2, marker='o', ms=6, mfc=color, mec=surface,
                mew=1.5, label=model, zorder=3, solid_joinstyle='round', solid_capstyle='round')
for ax, title in zip(axes, ('From memory', f'In context, {decoys} decoys')):
    ax.set_facecolor(surface)
    ax.set_title(title, loc='left', color=ink, fontsize=11.5)
    ax.set_xticks(list(ks)); ax.set_xlim(0.55, 6.45); ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('k (hops in the chain)', color=ink)
    ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
axes[0].set_ylabel('accuracy', color=ink)
axes[1].legend(frameon=False, loc='upper right', fontsize=9.5, labelcolor=ink)
fig.suptitle('Composing k facts the model knows: from memory vs. given in the prompt', x=0.01, ha='left', color=ink, fontsize=12.5, y=0.985)
fig.text(0.01, 0.915, "Each model on its own usable chains (every fact known); random 200 chains per k; bars: 95% intervals",
         color=muted, fontsize=9, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out, facecolor=surface)
print(out)
