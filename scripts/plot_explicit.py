"""Implicit vs. explicit accuracy on the same k-hop chains, one row per condition of `multihop.explicit`.

python plot_explicit.py OUT.png EXPLICIT [EXPLICIT ...]
Each EXPLICIT is an output of `multihop.explicit` (its calls.jsonl); rows follow ROWS.
"""
import json, logging, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import wilson
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

out, dirs = sys.argv[1], sys.argv[2:]
calls = [json.loads(line) for d in dirs for line in open(f'{d}/calls.jsonl')]
ks = sorted({c['k'] for c in calls})
ROWS = [('memory', 'DeepSeek', 'pretrained facts, from memory'),
        *[(f'decoys-{n}', 'DeepSeek', f'in the prompt, {n} decoy chains') for n in (2, 4, 8, 16, 32, 64, 128)],
        ('whole', 'DeepSeek', 'in the prompt, all 4,136 facts'),
        ('weights-hops', 'Qwen', 'fine-tuned facts, each hop asked alone'),
        ('weights', 'Qwen', 'fine-tuned facts, from the tuned model'),
        ('prompt', 'Qwen', 'in the prompt, 4 decoy chains (base model)')]
rows = [r for r in ROWS if any(c['condition'] == r[0] for c in calls)]
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
implicit, explicit = '#2a78d6', '#eb6834'  # categorical slots 1-2

plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.9), dpi=200)
fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
labels = []
for y, (cd, model, label) in enumerate(reversed(rows)):
    xs = [c for c in calls if c['condition'] == cd]
    n = len(xs)
    points = [(sum(c['implicit'] for c in xs), implicit), (sum(c['correct'] for c in xs), explicit)]
    ax.plot([p[0] / n for p in points], [y, y], color=base, lw=2, zorder=1, solid_capstyle='round')
    apart = 0.13 if abs(points[0][0] - points[1][0]) / n < 0.02 else 0  # tied points side by side, not hidden
    for (hits, color), dy in zip(points, (apart, -apart)):
        lo, hi = wilson(hits, n)
        ax.plot([lo, hi], [y + dy] * 2, color=color, lw=1.2, alpha=0.55, solid_capstyle='round', zorder=2)
        ax.plot(hits / n, y + dy, 'o', ms=7, color=color, mec=surface, mew=1.5, zorder=3)
    labels.append(f"{label}  (n={n}{' hops' if cd.endswith('hops') else ''})")
    print(f'{cd:12s} implicit {points[0][0]}/{n}  explicit {points[1][0]}/{n}')
ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels, color=ink, fontsize=9.5)
for y, (cd, model, _) in enumerate(reversed(rows)):
    if y and model != list(reversed(rows))[y - 1][1]:
        ax.axhline(y - 0.5, color=base, lw=1)
qwen = sum(r[1] == 'Qwen' for r in rows)
for name, lo, hi in (('Qwen3-14B', 0, qwen), ('DeepSeek V4.1 Flash', qwen, len(rows))):
    if hi > lo:
        ax.text(1.03, (lo + hi - 1) / 2, name, color=muted, fontsize=9, rotation=270, va='center', ha='left',
                transform=ax.get_yaxis_transform())
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('accuracy', color=ink)
ax.grid(axis='x', color=grid, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0); ax.tick_params(axis='y', colors=ink)
ax.plot([], [], 'o', color=implicit, label='implicit (reasoning off)')
ax.plot([], [], 'o', color=explicit, label='explicit (reasoning on)')
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9.5, labelcolor=ink)
fig.suptitle(f'Composing {"/".join(map(str, ks))} facts: answering in one pass vs. reasoning in text first',
             x=0.01, ha='left', color=ink, fontsize=12.5)
fig.text(0.01, 0.005, 'Same chains, prompt and facts in both; chains whose facts the model knows (memory, fine-tuned) '
         'or reads (prompt); bars: 95% intervals', color=muted, fontsize=8.5, ha='left', va='bottom')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out, facecolor=surface)
print(out)
