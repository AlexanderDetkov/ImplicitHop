"""Cut each reasoning trace after j hops and make the model answer from there.

python trace_cut.py RUN EXPLICIT
EXPLICIT is a names-N output of `multihop.explicit`. There is no system prompt: the user turn is the
facts and the question, and the model's turn is prefilled through DeepSeek V4.1's raw template so
that it answers at once. For j = 1..k-1 written hops:
- trace: the model's reasoning up to the end of the sentence that first names the j-th bridge, as
  its own thinking ('<think>{trace}</think>Answer:');
- trace-remaining: the same, with the question left written after it ("Remaining question: Who is
  the mother of David Waverly?");
- trace-in-user: the trace at the end of the user turn instead ('</think>Answer:');
- shortcut: no trace; the first j >= 2 hops as one more fact among the facts ("The mother of the
  father of X is Y.");
- corrupt: the trace with the j-th bridge swapped for the j-th entity of a random decoy chain; the
  answer `follows` the trace when it is that decoy chain's answer;
- corrupt-continue: the same, but the model goes on thinking before it answers;
- jump: the first two hops in one step, which the model fills in at once ('<think>The mother of the
  father of X is'); then it goes on thinking.
And on every read chain of RUN/abstract-names-v2, asked whole with reasoning off:
- fresh: the question as in every test ("Who is the mother of the father of X?");
- forward: the question in the order of the walk ("Start from X and take the father, then the
  mother. Who is it?").
If each written hop is worth one implicit hop, a cut with r = k - j hops left is as accurate as a
fresh question of k = r. Writes EXPLICIT/cut.jsonl.
"""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop.abstract import gold, show
from multihop.fireworks import Client
from multihop.grading import normalize, year_of
from multihop.probe import CACHE, grade
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache

CONDITIONS = ['trace', 'trace-remaining', 'trace-in-user', 'shortcut', 'fresh', 'forward']
run, explicit = Path(sys.argv[1]), Path(sys.argv[2])
traces = [json.loads(line) for line in open(explicit / 'calls.jsonl')]
model, n = traces[0]['model'], traces[0]['condition'].split('-')[1]
source = run / 'abstract-names-v2' / model / f'decoys-{n}'
chains = {t['id']: t for t in map(json.loads, open(source / 'chains.jsonl'))}
read = [c['chain'] for c in map(json.loads, open(source / 'calls.jsonl')) if c['hop'] is None and c['read']]


def phrase(t, j):
    """The first j hops of t: 'The mother of the father of X'."""
    out = t['names'][0]
    for pid in t['relations'][:j]:
        out = f"the {RELATIONS[pid]['noun']} of {out}"
    return 'T' + out[1:]


def shortcut(t, j):
    """t with its first j hops as one more fact, at a random place among its facts."""
    facts = list(t['facts'])
    facts.insert(random.Random(f"{t['id']}:{j}").randint(0, len(facts)), f"{phrase(t, j)} is {show(t['names'][j])}.")
    return dict(t, facts=facts)


def has(text, name):
    return f' {normalize(str(name))} ' in f' {normalize(text)} '


def forward(t):
    nouns = ', then the '.join(RELATIONS[pid]['noun'] for pid in t['relations'])
    return dict(t, question=f"Start from {t['names'][0]} and take the {nouns}. {RELATIONS[t['relations'][-1]]['wh']} is it?")


def decoy(t):
    """The entities of a random decoy chain in t's prompt, read off its facts."""
    nouns = sorted({RELATIONS[pid]['noun'] for pid in t['relations']}, key=len, reverse=True)
    after = {}
    for f in t['facts']:
        noun = next(n for n in nouns if f.startswith(f'The {n} of '))
        subject, value = f[len(f'The {noun} of '):-1].rsplit(' is ', 1)
        after[subject] = value
    path = [random.Random(t['id']).choice(sorted(set(after) - set(after.values()) - {t['names'][0]}))]
    while len(path) <= t['k']:
        path.append(after[path[-1]])
    return path


def prompt(t, turn, trace=''):
    facts, trace = '\n'.join(t['facts']), trace and f'\n\nReasoning so far:\n{trace}'
    user = f"Facts:\n{facts}\n\nQuestion: {t['question']}\nGive your answer as: Answer: <answer>{trace}"
    return f'<｜begin▁of▁sentence｜><｜User｜>{user}<｜Assistant｜>{turn}'


calls = [dict(condition=cd, chain=i, k=chains[i]['k'], j=0, prompt=prompt(f(chains[i]), '</think>Answer:'))
         for cd, f in [('fresh', dict), ('forward', forward)] for i in read]
CONTINUE = ('corrupt-continue', 'jump')  # the model goes on thinking
for c in traces:
    t, d = chains[c['chain']], decoy(chains[c['chain']])
    calls.append(dict(chain=c['chain'], k=c['k'], j=2, condition='jump', prompt=prompt(t, f'<think>{phrase(t, 2)} is')))
    for j in range(1, c['k']):
        name = t['names'][j].lower().removeprefix('the ')
        i = c['reasoning'].lower().index(name)
        end = i + re.search(r'[.\n]', c['reasoning'][i:]).end()
        trace, bad = c['reasoning'][:end].strip(), (c['reasoning'][:i] + d[j] + c['reasoning'][i + len(name):end]).strip()
        left = composed(t['relations'][j:], show(t['names'][j]))
        cut = dict(chain=c['chain'], k=c['k'], j=j)
        calls += [dict(cut, condition='trace', trace=trace, prompt=prompt(t, f'<think>{trace}</think>Answer:')),
                  dict(cut, condition='trace-remaining', trace=trace,
                       prompt=prompt(t, f'<think>{trace}\nRemaining question: {left}</think>Answer:')),
                  dict(cut, condition='trace-in-user', trace=trace, prompt=prompt(t, '</think>Answer:', trace)),
                  dict(cut, condition='corrupt', trace=bad, decoy=d, prompt=prompt(t, f'<think>{bad}</think>Answer:')),
                  dict(cut, condition='corrupt-continue', trace=bad, decoy=d, prompt=prompt(t, f'<think>{bad}'))]
        if j >= 2:
            calls.append(dict(cut, condition='shortcut', prompt=prompt(shortcut(t, j), '</think>Answer:')))
client = Client(Cache(CACHE))
jobs = [(model, None, dict(prompt=c['prompt'], temperature=0, max_tokens=4096 if c['condition'] in CONTINUE else 48))
        for c in calls]
for c, r in zip(calls, client.map(jobs)):
    text = r['content']
    if c['condition'] in CONTINUE:  # no answer if the thinking never ends
        c['continued'], _, text = text.rpartition('</think>') if '</think>' in text else (text, '', '')
    c.update(question=chains[c['chain']]['question'], response=text.strip())
grade(calls, [chains[c['chain']]['answer'] for c in calls], client)
corrupt = [c for c in calls if 'decoy' in c]
follows = [dict(c) for c in corrupt]
grade(follows, [gold(year_of(c['decoy'][-1]) if isinstance(chains[c['chain']]['names'][-1], int) else c['decoy'][-1])
                for c in corrupt], client)
for c, f in zip(corrupt, follows):
    c['follows'] = f['correct']
for c in calls:
    if c['condition'] == 'jump':
        names = [show(x) for x in chains[c['chain']]['names']]
        c.update(jumped=has(re.split(r'[.\n]', c['continued'], maxsplit=1)[0], names[2]), backfills=has(c['continued'], names[1]))
with open(explicit / 'cut.jsonl', 'w') as f:
    f.writelines(json.dumps({k: v for k, v in c.items() if k != 'prompt'}) + '\n' for c in calls)

pct = lambda xs, key='correct': f"{100 * sum(c[key] for c in xs) / len(xs):.0f}% of {len(xs)}" if xs else '-'
left = lambda cd, r: [c for c in calls if c['condition'] == cd and c['k'] - c['j'] == r]
print('Accuracy:')
print(f"{'hops left':9s}" + ''.join(f'{cd:>17s}' for cd in CONDITIONS))
for r in range(1, 7):
    print(f'{r:9d}' + ''.join(f'{pct(left(cd, r)):>17s}' for cd in CONDITIONS))
print('\nCorrupted bridge: the answer follows the trace (decoy chain) or the facts (true chain):')
print(f"{'hops left':9s}" + ''.join(f'{f"{cd} {key}":>26s}' for cd in ('corrupt', 'corrupt-continue') for key in ('follows', 'true')))
for r in range(1, 6):
    print(f'{r:9d}' + ''.join(f'{pct(left(cd, r), key):>26s}' for cd in ('corrupt', 'corrupt-continue')
                              for key in ('follows', 'correct')))
print('\nJump: two hops in one step, then the model goes on thinking:')
print(f"{'k':>9s}{'jump right':>17s}{'writes hop 1':>17s}{'correct':>17s}{'when jump wrong':>17s}")
for k in range(2, 7):
    xs = [c for c in calls if c['condition'] == 'jump' and c['k'] == k]
    print(f'{k:9d}' + ''.join(f'{pct(x, key):>17s}' for x, key in
                              [(xs, 'jumped'), (xs, 'backfills'), (xs, 'correct'), ([c for c in xs if not c['jumped']], 'correct')]))
