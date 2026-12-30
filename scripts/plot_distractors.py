"""Accuracy by k from memory and in the prompt among more and more distractors, for one model.

python plot_distractors.py RUN MODEL OUT.png FT N [N ...]
Memory is RUN/evaluations/MODEL; each N is RUN/abstract-syllables/MODEL/decoys-N (look-alike chains,
syllable names); the whole knowledge base is FT/longcontext/MODEL (all 4,136 facts of a fine-tuning
run, realistic names), whose k = 1 is every fact asked alone. Prompt conditions count chains whose
hops are all read.
"""
import json, logging, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ci import offsets, wilson
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

run, model, out, ft = sys.argv[1:5]
decoys = [int(n) for n in sys.argv[5:]]
load = lambda path: [json.loads(line) for line in open(path)]


def acc(calls, k, keep):
    xs = [c['correct'] for c in calls if c['k'] == k and keep(c)]
    return sum(xs), len(xs)


ink, muted, grid, base, surface = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
ramp = ['#86b6ef', '#719fd8', '#5c89c1', '#4874ab', '#345f95', '#214a80', '#0d366b'][-len(decoys):]  # validated ordinal ramp
composed = lambda c: c['hop'] is None and c['read']
series = [('from memory', load(f'{run}/evaluations/{model}/calls.jsonl'), lambda c: True, '#eb6834', 's', '-')]
for n, color in zip(decoys, ramp):
    series.append((f'in the prompt, {n} decoy chains', load(f'{run}/abstract-syllables/{model}/decoys-{n}/calls.jsonl'),
                   composed, color, 'o', '-'))
whole = load(f'{ft}/longcontext/{model}/calls.jsonl')
for c in whole:  # every fact asked alone stands for k = 1
    if c['hop'] is not None:
        c.update(k=1, hop=None, read=True)
series.append(('in the prompt, all 4,136 facts of the\nfine-tuning set (realistic names)',
               [c for c in whole if c['condition'] == 'full'], composed, '#1baf7a', 'D', '--'))

plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'sans-serif'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
ks = range(1, 7)
for (label, calls, keep, color, marker, style), dx in zip(series, offsets(len(series), 0.45)):
    stats = [(k + dx, *acc(calls, k, keep)) for k in ks]
    stats = [(x, hits, n) for x, hits, n in stats if n]
    for x, hits, n in stats:
        lo, hi = wilson(hits, n)
        ax.plot([x, x], [lo, hi], color=color, lw=1.2, solid_capstyle='round', zorder=2)
    ax.plot([x for x, _, _ in stats], [hits / n for _, hits, n in stats], color=color, lw=2, ls=style,
            solid_joinstyle='round', solid_capstyle='round', marker=marker, ms=6, mfc=color, mec=surface, mew=1.5,
            label=label, zorder=3)
    print(f'{label!r:60s}', ' '.join(f'{hits}/{n}' for _, hits, n in stats))
ax.set_xticks(list(ks)); ax.set_xlim(0.55, 6.45); ax.set_ylim(-0.02, 1.04)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_xlabel('k (hops in the chain)', color=ink); ax.set_ylabel('accuracy', color=ink)
ax.grid(axis='y', color=grid, lw=1); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(base); ax.tick_params(colors=muted, length=0)
ax.set_title(f'{model}: composing k facts from memory vs. from the prompt, by distractors', loc='left',
             color=ink, fontsize=12, pad=34)
ax.text(0, 1.025, 'Chains whose facts are all known (memory) or all read (prompt); n decoy chains add n·k facts with\n'
        'the same relations as the asked chain; syllable names except the dashed line; bars: 95% intervals',
        transform=ax.transAxes, color=muted, fontsize=8.5)
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=9.5, labelcolor=ink)
fig.tight_layout(); fig.savefig(out, facecolor=surface)
print(out)
