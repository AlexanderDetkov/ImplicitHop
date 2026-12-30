"""Facts in the weights by fine-tuning, in the prompt, or split, on the chains of one `finetune` run.

python plot_tuned.py FT OUT.png [RUN]
Left: the weights group on the same chains in every condition (usable: every trained fact known; read
in both prompt conditions); with RUN, the base model's memory-only accuracy on RUN's real chains, on
its own (other) chains. Right: the split groups, each on its own usable and read chains.
"""
import json, sys
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

ft, out, run = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(2, 7)
calls = [json.loads(l) for l in open(f'{ft}/tests/calls.jsonl')]
config = json.load(open(f'{ft}/config.json'))
asked = defaultdict(dict)
for c in calls:
    if c['condition'] != 'probe' and c['hop'] is None:
        asked[c['chain']][c['condition']] = c
ok = lambda c: c['usable'] and c['read']


def series(ax, rows, label, color, marker, dx):
    stats = [(sum(c['correct'] for c in rows if c['k'] == k), sum(c['k'] == k for c in rows)) for k in ks]
    print(f'{label:45s}', ' '.join(f'{h}/{n}' for h, n in stats))
    xs = [k + dx for k in ks]
    for x, (h, n) in zip(xs, stats):
        if n:
            ax.plot([x, x], wilson(h, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
    ax.plot(xs, [h / n if n else float('nan') for h, n in stats], color=color, lw=2, marker=marker, ms=7, mfc=color,
            mec=surface, mew=1.5, label=label, zorder=3, solid_joinstyle='round', solid_capstyle='round')


plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=200, sharey=True)
fig.patch.set_facecolor(surface)
# categorical slots 1-4 (orange one step darker), validated all-pairs; marker shape as secondary encoding
matched = [r for r in asked.values() if {'weights', 'prompt', 'both'} <= r.keys() and all(ok(c) for c in r.values())]
left = [('in the weights (fine-tuned)', 'weights', '#d95926', 'o'), ('in the prompt (base model)', 'prompt', '#2a78d6', 's'),
        ('in both (fine-tuned + prompt)', 'both', '#1baf7a', '^')]
for (label, cd, color, marker), dx in zip(left, offsets(4, 0.3)):
    series(axes[0], [r[cd] for r in matched], label, color, marker, dx)
if run:
    memory = [json.loads(l) for l in open(f"{run}/evaluations/{config['model'].replace(':', '_').replace('/', '_')}/calls.jsonl")]
    series(axes[0], memory, 'real chains from pretraining (other chains)', muted, 'D', offsets(4, 0.3)[3])
right = [('weights → prompt', 'weights-prompt', '#d95926', 'o'), ('prompt → weights', 'prompt-weights', '#2a78d6', 's'),
         ('weights → pretraining', 'weights-memory', '#eda100', 'D'), ('pretraining alone, from the real bridge', 'memory', '#1baf7a', '^')]
for (label, cd, color, marker), dx in zip(right, offsets(4, 0.3)):
    series(axes[1], [r[cd] for r in asked.values() if cd in r and ok(r[cd])], label, color, marker, dx)
titles = (f'Whole chain in one place ({len(matched)} chains, the same in each)', 'Chain split between two places')
decoys = json.load(open(f'{ft}/tests/summary.json'))['decoys']
for ax, title in zip(axes, titles):
    ax.axhline(1 / (decoys + 1), color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(6.42, 1 / (decoys + 1) + 0.012, f'chance: one of the prompt\'s {decoys + 1} final answers', color=muted,
            fontsize=8, ha='right', va='bottom')
    ax.set_facecolor(surface)
    ax.set_title(title, loc='left', color=ink, fontsize=11.5)
    ax.set_xticks(list(ks)); ax.set_xlim(1.55, 6.45); ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('k (hops in the chain)', color=ink)
    ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
    ax.legend(frameon=False, loc='upper right', fontsize=9.5, labelcolor=ink)
axes[0].set_ylabel('accuracy', color=ink)
fig.suptitle(f"Composing facts taught by fine-tuning ({config['model']}, LoRA r={config['rank']})",
             x=0.01, ha='left', color=ink, fontsize=12.5, y=0.985)
fig.text(0.01, 0.925, 'Invented names; a chain counts when the tuned model knows every trained fact and reads every prompt '
         'fact; 4 decoy chains in each prompt; bars: 95% intervals', color=muted, fontsize=9, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out, facecolor=surface)
print(out)
