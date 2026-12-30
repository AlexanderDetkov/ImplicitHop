"""Two-hop composition by where the facts are, over every fine-tuning run: one point per run and condition.

python plot_tuned_summary.py RUN OUT.png FT [FT ...]
Each FT is a `finetune` output under RUN/finetune. Fine-tuned conditions count chains whose trained facts the
tuned model knows (and whose prompt facts it reads); pretrained ones count RUN's real chains whose facts the
model knows, asked of the base model and of the tuned one.
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import wilson
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from multihop.probe import slug

run, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
colors = {'Qwen3-14B': '#2a78d6', 'Llama-3.1-8B-Instruct': '#eb6834'}  # categorical slots 1-2
rows = [('prompt', 'all facts in the prompt (base model)'),
        ('both', 'in the prompt and fine-tuned'),
        ('base-real', 'pretrained facts (base model)'),
        ('tuned-real', 'pretrained facts (fine-tuned model)'),
        ('prompt-weights', 'prompt hop → fine-tuned hop'),
        ('weights-prompt', 'fine-tuned hop → prompt hop (chance ≈ 19%)'),
        ('weights', 'all facts fine-tuned, learned apart'),
        ('together', 'all facts fine-tuned, learned together'),
        ('ordered', 'all facts fine-tuned, in layer order'),
        ('weights-memory', 'fine-tuned hop → pretrained hop')]


def two_hop(path, condition=None):
    calls = [json.loads(l) for l in open(path)]
    calls = [c for c in calls if c['k'] == 2 and (condition is None or c.get('condition') == condition and c['hop'] is None
                                                  and c['usable'] and c['read'])]
    return sum(c['correct'] for c in calls), len(calls)


points = []  # (row, model, hits, n)
for name in names:
    ft = f'{run}/finetune/{name}'
    model = json.load(open(f'{ft}/config.json'))['model']
    label = model.split('/')[-1]
    for cd, _ in rows:
        if cd == 'base-real':
            continue
        if cd == 'tuned-real':
            # the forgetting check named the tuned model by its adapter's path from the project root
            adapter = os.path.relpath(os.path.abspath(f'{ft}/adapter'), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
            path = f"{run}/evaluations/{slug(model + '+' + adapter)}/calls.jsonl"
            if os.path.exists(path):
                points.append((cd, label, *two_hop(path)))
            continue
        hits, n = two_hop(f'{ft}/tests/calls.jsonl', cd)
        if n:
            points.append((cd, label, hits, n))
for model in sorted({json.load(open(f'{run}/finetune/{n}/config.json'))['model'] for n in names}):
    points.append(('base-real', model.split('/')[-1], *two_hop(f'{run}/evaluations/{slug(model)}/calls.jsonl')))

plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=200)
fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
y = {cd: len(rows) - 1 - i for i, (cd, _) in enumerate(rows)}
for cd, label, hits, n in points:
    same = [p for p in points if p[0] == cd and p[1] == label]
    dy = (same.index((cd, label, hits, n)) - (len(same) - 1) / 2) * 0.16
    lo, hi = wilson(hits, n)
    ax.plot([lo, hi], [y[cd] + dy] * 2, color=colors[label], lw=1.2, solid_capstyle='round', zorder=2)
    ax.plot(hits / n, y[cd] + dy, 'o', ms=6.5, color=colors[label], mec=surface, mew=1.3, zorder=3)
    print(f'{cd:15s} {label:22s} {hits}/{n}')
ax.set_yticks(list(y.values())); ax.set_yticklabels([t for _, t in rows], color=ink)
ax.axhline(5.5, color=base, lw=1)
ax.set_xlim(-0.02, 1.02); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('two-hop accuracy, on chains whose facts the model knows', color=ink)
ax.grid(axis='x', color=grid, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0); ax.tick_params(axis='y', colors=ink)
for label, color in colors.items():
    ax.plot([], [], 'o', color=color, label=label)
ax.legend(frameon=False, loc='lower right', fontsize=9.5, labelcolor=ink)
fig.suptitle('Two-hop questions fail whenever the bridge must be recalled from fine-tuned weights', x=0.01, ha='left', color=ink, fontsize=12.5, y=0.985)
fig.text(0.01, 0.935, 'One point per fine-tuning run (seeds, recipes); invented names for fine-tuned and prompt facts; '
         '4 decoy chains in each prompt; bars: 95% intervals', color=muted, fontsize=8.5, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out, facecolor=surface)
print(out)
