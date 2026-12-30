"""Does the style of invented names matter? Prompt only and half/half, with syllable vs realistic names.

python plot_names.py RUN DECOYS OUT.png MODEL
Same chains in every line: usable, k >= 2, with enough real decoys, read in every prompt condition.
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson

run, decoys, out, model = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
# color = how the prompt's entities are named (categorical slots 1-4, orange one step darker; validated all-pairs)
MEMORY = ('memory only', '#d95926', 'o', 'evaluations/{m}')
panels = [('Prompt only', [MEMORY,
                           ('invented names, syllables (Krirgetus)', '#2a78d6', 's', 'abstract-syllables/{m}/decoys-{n}'),
                           ('invented names, realistic (Mark Whitaker)', '#eda100', 'D', 'abstract/{m}/decoys-{n}'),
                           ('real names (prompt + memory)', '#1baf7a', '^', 'abstract-real-store/{m}/decoys-{n}')]),
          ('Half prompt, half memory', [MEMORY,
                                        ('invented names, syllables (Krirgetus)', '#2a78d6', 's', 'mixed-syllables/{m}/decoys-{n}'),
                                        ('invented names, realistic (Mark Whitaker)', '#eda100', 'D', 'mixed/{m}/decoys-{n}')])]
ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ks = range(2, 7)


def composed(path):
    return {c['chain']: c for c in map(json.loads, open(path)) if c.get('hop') is None}


load = lambda p: composed(f"{run}/{p.format(m=model, n=decoys)}/calls.jsonl")
calls = {p: load(p) for _, lines in panels for *_, p in lines}
prompts = [c for p, c in calls.items() if p != MEMORY[3]]
ids = [i for i in prompts[-1] if all(i in c and c[i]['read'] for c in prompts)]
memory = calls[MEMORY[3]]
k = {i: memory[i]['k'] for i in ids}
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=200, sharey=True)
for ax, (title, lines) in zip(axes, panels):
    for (label, color, marker, p), dx in zip(lines, offsets(len(lines), 0.27)):
        stats = [(sum(calls[p][i]['correct'] for i in ids if k[i] == kk), sum(k[i] == kk for i in ids)) for kk in ks]
        print(title, '|', label, [f'{h / n:.2f}' for h, n in stats])
        xs = [kk + dx for kk in ks]
        for x, (h, n) in zip(xs, stats):
            ax.plot([x, x], wilson(h, n), color=color, lw=1.2, solid_capstyle='round', zorder=2)
        ax.plot(xs, [h / n for h, n in stats], color=color, lw=2, marker=marker, ms=7, mfc=color, mec=surface,
                mew=1.5, label=label, zorder=3, solid_joinstyle='round', solid_capstyle='round')
    ax.set_title(title, loc='left', color=ink, fontsize=11.5)
    ax.set_facecolor(surface)
    ax.set_xticks(list(ks)); ax.set_xlim(1.55, 6.45); ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('k (hops in the chain)', color=ink)
    ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
axes[0].set_ylabel('accuracy', color=ink)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='lower center', ncol=2, fontsize=9.5, labelcolor=ink)
fig.patch.set_facecolor(surface)
fig.suptitle(f'Syllable vs realistic invented names ({model}, {decoys} decoys)', x=0.01, ha='left', color=ink, fontsize=12.5, y=0.985)
fig.text(0.01, 0.925, 'Same chains in every line: usable, read in every prompt condition; chains per k: '
         + ', '.join(str(sum(k[i] == kk for i in ids)) for kk in ks) + '; bars: 95% intervals', color=muted, fontsize=9, ha='left')
fig.tight_layout(rect=(0, 0.1, 1, 0.92)); fig.savefig(out, facecolor=surface)
print(out)
