"""Accuracy by k: from memory and in-context per decoy count; python plot_decoys.py RUN MODEL OUT.png N [N ...]"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, model, out = sys.argv[1:4]
decoys = [int(n) for n in sys.argv[4:]]
def acc(calls, k, keep):
    xs = [c['correct'] for c in calls if c['k'] == k and keep(c)]
    return sum(xs) / len(xs), sum(xs), len(xs)
memory = list(map(json.loads, open(f'{run}/evaluations/{model}/calls.jsonl')))
series = [('from memory', memory, lambda c: True, '#eb6834', 's')]
ramp = {4: ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b'],
        5: ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281'],
        7: ['#86b6ef', '#719fd8', '#5c89c1', '#4874ab', '#345f95', '#214a80', '#0d366b']}[len(decoys)]  # validated ordinal ramps
for n, color in zip(decoys, ramp):
    calls = list(map(json.loads, open(f'{run}/abstract/{model}/decoys-{n}/calls.jsonl')))
    series.append((f'in context, {n} decoys', calls, lambda c: c['hop'] is None and c['read'], color, 'o'))

ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
ks = range(1, 7)
for (label, calls, keep, color, marker), dx in zip(series, offsets(len(series))):
    stats = [acc(calls, k, keep) for k in ks]
    xs = [k + dx for k in ks]
    for x, (y, hits, n) in zip(xs, stats):
        lo, hi = wilson(hits, n)
        ax.plot([x, x], [lo, hi], color=color, lw=1.2, solid_capstyle='round', zorder=2)
    ax.plot(xs, [y for y, _, _ in stats], color=color, lw=2, solid_joinstyle='round', solid_capstyle='round', marker=marker,
            ms=6, mfc=color, mec=surface, mew=1.5, label=label, zorder=3)
ax.set_xticks(list(ks)); ax.set_xlim(0.55, 6.45); ax.set_ylim(-0.02, 1.04)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('k (hops in the chain)', color=ink); ax.set_ylabel('accuracy', color=ink)
ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
ax.set_title(f'{model}: composing k facts, from memory vs. given in the prompt', loc='left', color=ink, fontsize=12, pad=26)
ax.text(0, 1.035, 'Usable chains only (every fact known); random 200 chains per k; bars: 95% intervals',
        transform=ax.transAxes, color=muted, fontsize=9)
leg = ax.legend(frameon=False, loc='upper right', fontsize=9.5, labelcolor=ink)
fig.tight_layout(); fig.savefig(out, facecolor=surface)
print(out)
