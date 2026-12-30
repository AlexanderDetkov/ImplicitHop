"""Per condition: in context (invented names), from memory, and in context + memory (real names), one line per model.

python plot_incontext.py RUN ABSTRACT DECOYS OUT.png MODEL [MODEL ...]
ABSTRACT is the invented-names output under RUN (abstract, abstract-names-v2); real names are from
abstract-real-store. Each model is shown on the same chains in every condition: usable, with enough
real decoys, read in both in-context versions. The dashed line is the decoys' chance level.
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, abstract, decoys, out, models = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
conditions = [('In-context', 'invented names, facts in the prompt', abstract + '/{m}/decoys-{n}'),
              ('Memory', 'nothing in the prompt', 'evaluations/{m}'),
              ('In-context + Memory', 'real names, facts in the prompt', 'abstract-real-store/{m}/decoys-{n}')]
# validated all-pairs (see plot_mixed.py); marker shape as secondary encoding
styles = [('#2a78d6', 's'), ('#d95926', 'o'), ('#1baf7a', '^')]
names = {'deepseek-v4p1-flash-1017': 'DeepSeek V4.1 Flash', 'kimi-k3': 'Kimi K3', 'nemotron-3-ultra-nvfp4': 'Nemotron 3 Ultra'}
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(2, 7)


def composed(path):
    return {c['chain']: c for c in map(json.loads, open(path)) if c.get('hop') is None}


calls = {m: [composed(f"{run}/{p.format(m=m, n=decoys)}/calls.jsonl") for *_, p in conditions] for m in models}
ids = {m: [i for i in cs[2] if cs[2][i]['read'] and cs[0][i]['read'] and cs[0][i]['k'] in ks] for m, cs in calls.items()}
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 11})
fig, axes = plt.subplots(1, len(conditions), figsize=(4.2 * len(conditions), 4.4), dpi=200, sharey=True)
for j, (ax, (title, note, _)) in enumerate(zip(axes, conditions)):
    if title != 'Memory':
        ax.axhline(1 / (decoys + 1), color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(1.65, 1 / (decoys + 1) + 0.015, f'chance (1/{decoys + 1})', color=muted, fontsize=8.5, ha='left',
                va='bottom')
    for model, (color, marker), dx in zip(models, styles, offsets(len(models), 0.24)):
        cs = calls[model][j]
        stats = [(sum(cs[i]['correct'] for i in ids[model] if calls[model][0][i]['k'] == kk),
                  sum(calls[model][0][i]['k'] == kk for i in ids[model])) for kk in ks]
        print(title, model, [f'{h}/{n}={h / n:.2f}' for h, n in stats])
        xs = [kk + dx for kk in ks]
        for x, (h, n) in zip(xs, stats):
            ax.plot([x, x], wilson(h, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
        ax.plot(xs, [h / n for h, n in stats], color=color, lw=2, marker=marker, ms=7, mfc=color, mec=surface,
                mew=1.5, label=names.get(model, model), zorder=3, solid_joinstyle='round', solid_capstyle='round')
    ax.set_title(title, loc='left', color=ink, fontsize=11.5, pad=18)
    ax.text(0, 1.012, note, transform=ax.transAxes, color=muted, fontsize=8.5, va='bottom', ha='left')
    ax.set_facecolor(surface)
    ax.set_xticks(list(ks)); ax.set_xlim(1.6, 6.4); ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('k (hops in the chain)', color=ink)
    ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
axes[0].set_ylabel('accuracy', color=ink)
fig.patch.set_facecolor(surface)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='lower center', ncol=len(models), fontsize=10,
           labelcolor=ink)
fig.suptitle(f'Composing k known facts: in-context, memory, and both ({decoys} decoys)', x=0.01, ha='left',
             color=ink, fontsize=12.5, y=0.985)
counts = '; '.join(f"{names.get(m, m)} " + ', '.join(str(sum(calls[m][0][i]['k'] == kk for i in ids[m])) for kk in ks)
                   for m in models)
fig.text(0.01, 0.905, f'Same chains per model in every condition; chains per k = 2..6: {counts}; bars: 95% intervals',
         color=muted, fontsize=9, ha='left')
fig.tight_layout(rect=(0, 0.07, 1, 0.9)); fig.savefig(out, facecolor=surface)
print(out)
