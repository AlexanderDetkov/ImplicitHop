"""Does a model infer a monoid law from the edges in its prompt? python -m multihop.monoid OUT [--law L] [--n ...]

N places and two moves, `a` a uniform random permutation and `b` tied to it by one law:
- inverse, ab = ba = e (the paper's inverse cell, world-models `worldmodels/worlds/inverse.json`
  and its sampler): every b-edge is shown, a few a-edges are held, and a held a(s) is the place
  whose b-edge enters s;
- composition, aa = b: every a-edge is shown, a few b-edges are held, and a held b(s) is a(a(s)).
k = max(2, N/10) edges are held, each on a cycle of a of length >= 3, so the answer is neither s nor
where the shown move goes from s (`copy`).

Inverse is told as moves between places ("From Tavo, going left leads to Rimu."), with the moves
named left/right, whose meaning already says one undoes the other, or with two invented words.
Composition is told as relations between people ("The parent of Tavo is Rimu."), named
parent/grandparent, whose meaning already says one is the other twice, or with two invented words.
Parent is a permutation, as in the paper, so some families loop. Each held edge is asked three ways:
- random: the facts in random order;
- suggestive: some instances of the law sit together. Inverse: half the shown a-edges sit right
  before the b-edge that undoes them (pairing all would leave the answers' facts the only unpaired
  ones). Composition: up to half the shown b-edges sit right after their two a-steps, each fact in
  at most one group;
- rule: random order, with one sentence stating the law.
The model is also asked, in random and in suggestive order, how the two moves are related, in one
word, so the rule must be its first word; a judge reads whether the answer states the law.

Reasoning is off, as everywhere in this project. Writes OUT/config.json, calls.jsonl, summary.json.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import worldmodels
from worldmodels.data import certify
from worldmodels.presentation import Presentation
from worldmodels.sampling import compose

from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, JUDGE, mean
from multihop.record import create, save_source, write_json
from multihop.wikidata import Cache

WORLD = Path(worldmodels.__file__).parent / 'worlds' / 'inverse.json'
LAWS = ('inverse', 'composition')
NAMINGS = {'inverse': ('left-right', 'invented'), 'composition': ('parent', 'invented')}
MEANINGFUL = {'inverse': ('left', 'right'), 'composition': ('parent', 'grandparent')}
CONDITIONS = ('random', 'suggestive', 'rule')
NONCE = ('dax', 'wug', 'blick', 'fep', 'zorp', 'kiv', 'tulk', 'mib', 'vosh', 'grell', 'pim', 'snop')
ONSETS = 'b d f g k l m n p r s t v z'.split()
VOWELS = 'a e i o u'.split()
KIND = {'inverse': 'place', 'composition': 'person'}
LISTED = re.compile(r'^There are \d+ \w+: (.*?)\. ')
RULE_SYSTEM = 'Answer with one word only. If you are not sure, give your best guess.'
RULE_PARAMS = dict(IMPLICIT, max_tokens=8)


def presentation(law):
    if law == 'inverse':
        return Presentation.from_dict(json.load(open(WORLD))['presentation'])
    return Presentation.from_dict(dict(generators=['a', 'b'], relations=[
        dict(name='composition', equations=[[['a', 'a'], ['b']]])]))


def sample(law, n, seed):
    """The world's action: inverse by the paper's sampler; composition takes the same a (the
    sampler with no law draws a first from the same seed) and sets b = a then a."""
    if law == 'inverse':
        return presentation(law).sample(n, seed=seed, sampler='inverse')
    a = Presentation(('a', 'b'), ()).sample(n, seed=seed, sampler='permutations').maps[n]
    return presentation(law).action(dict(a=a, b=compose(a, a)), kind='permutations')


def places(n, rng):
    """n invented place names, two open syllables each (Tavo, Rimu); never a move's word."""
    pool = [(a + b + c + d).capitalize() for a in ONSETS for b in VOWELS for c in ONSETS for d in VOWELS]
    return rng.sample(pool, n)


def rule_sentence(law, words):
    if law == 'inverse':
        return (f'The two moves undo each other: if going {words[0]} from one place leads to another, going '
                f'{words[1]} from there leads back, and the other way round. ')
    return f'The {words[1]} of a person is the {words[0]} of their {words[0]}. '


def tell(law, a, b, held, names, words, rng, condition):
    """The prompt's facts: a head naming the places and moves, then the shown edges, one per line.

    words = (word of a, word of b); `held` are the states whose held move is hidden. The random
    order is drawn first, so the other conditions change nothing else; the suggestive order
    regroups the random one with an rng of its own.
    """
    hidden = 0 if law == 'inverse' else 1
    seen = [(s, 0, a[s]) for s in range(len(a)) if hidden != 0 or s not in held] + \
           [(s, 1, b[s]) for s in range(len(b)) if hidden != 1 or s not in held]
    rng.shuffle(seen)
    listed = rng.sample(names, len(names))
    pair = rng.sample(words, 2)
    if condition == 'suggestive' and law == 'inverse':
        undo = {(s, t): (s, 1, t) for s, m, t in seen if m == 1}
        units = [[e, undo.pop((e[2], e[0]))] for e in seen if e[1] == 0]
        split = random.Random(rng.random())
        broken = set(map(id, split.sample(units, len(units) // 2)))
        units = [part for u in units for part in ([[e] for e in u] if id(u) in broken else [u])]
        units += [[e] for e in undo.values()]
        split.shuffle(units)
        seen = [e for u in units for e in u]
    elif condition == 'suggestive':
        split = random.Random(rng.random())
        step = {s: (s, 0, t) for s, m, t in seen if m == 0}
        groups = [[step[e[0]], step[step[e[0]][2]], e] for e in seen if e[1] == 1]
        groups = [g for g in groups if len(set(g)) == 3]  # a fixed point would list one step twice
        split.shuffle(groups)
        used, units = set(), []
        for g in groups:
            if len(units) < sum(e[1] == 1 for e in seen) // 2 and not used & set(g):
                units.append(g)
                used |= set(g)
        units += [[e] for e in seen if e not in used]
        split.shuffle(units)
        seen = [e for u in units for e in u]
    law_text = rule_sentence(law, words) if condition == 'rule' else ''
    if law == 'inverse':
        head = (f'There are {len(names)} places: {", ".join(listed)}. From every place there are two moves, '
                f'{pair[0]} and {pair[1]}. Each move is deterministic: from a given place it always leads to one '
                f'particular place. {law_text}Not every move has been observed.\n\nObserved moves:\n')
        return head + '\n'.join(f'From {names[s]}, going {words[m]} leads to {names[t]}.' for s, m, t in seen), pair
    head = (f'There are {len(names)} people: {", ".join(listed)}. Every person has one {pair[0]} and one {pair[1]}, '
            f'each of them one of these people. {law_text}Not every fact has been recorded.\n\nRecorded facts:\n')
    return head + '\n'.join(f'The {words[m]} of {names[s]} is {names[t]}.' for s, m, t in seen), pair


def held_question(law, context, name, word):
    kind = KIND[law]
    system = f'Answer with only the name of a {kind}, with no explanation. If you are not sure, give your best guess.'
    question = f'From {name}, where does going {word} lead?' if law == 'inverse' else f'Who is the {word} of {name}?'
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': f'{context}\n\nQuestion: {question}\n'
                                        f'Answer with only the name of a {kind}, with no explanation.'}]


def rule_question(law, context, pair):
    things = f'going {pair[0]} and going {pair[1]}' if law == 'inverse' else f'{pair[0]} and {pair[1]}'
    return [{'role': 'system', 'content': RULE_SYSTEM},
            {'role': 'user', 'content': f'{context}\n\nQuestion: In one word, how are {things} related?\n'
                                        'Answer with one word only.'}]


def judge_question(law, pair, response):
    rubric = ('Does the answer say that the two moves undo each other: that they are inverse or opposite moves, so '
              'that making one and then the other brings you back to where you started? Saying only that they differ, '
              'or describing particular places, is not enough.' if law == 'inverse' else
              'Does the answer say that one relation is the other applied twice: that one of them, taken twice in a row, '
              'gives the other (for example "twice", "double", "square", "composition", or that one is the other of the '
              'other)? An answer that says they undo each other, or only that they differ, is a no.')
    shown = ('observations of two moves between places' if law == 'inverse' else
             'recorded facts about two relations between people')
    return [{'role': 'user', 'content':
             f'Someone was shown {shown}, "{pair[0]}" and "{pair[1]}", and asked how the two are related. '
             f'Their answer:\n\n{response}\n\n{rubric} Reply with only yes or no.'}]


def plan(law, sizes, worlds, seed=0):
    """Every call: per world and naming, each held edge in every condition, and the rule question in
    random and suggestive order. Both namings share the world's places, holes and fact order."""
    calls, hidden = [], 0 if law == 'inverse' else 1
    for n in sizes:
        k, made, attempt = max(2, n // 10), 0, 0
        while made < worlds:
            wseed = seed + 100_000 * n + attempt
            attempt += 1
            rng = random.Random(wseed)
            action = sample(law, n, wseed)
            a, b = action.maps[n], action.maps[n + 1]
            target, shown = (a, b) if hidden == 0 else (b, a)
            eligible = [s for s in range(n) if target[s] not in (s, shown[s])]
            if len(eligible) < k:
                continue
            held = sorted(rng.sample(eligible, k))
            certify(action, [(s, n + hidden, target[s]) for s in held])  # every hole is entailed by the law
            names = places(n, rng)
            first = rng.random() < 0.5  # which word each move gets
            nonce = rng.sample(NONCE, 2)
            order = rng.random()
            for naming in NAMINGS[law]:
                words = MEANINGFUL[law] if naming != 'invented' else tuple(nonce)
                if law == 'inverse' and not first:  # inverse is symmetric; parent must stay the step
                    words = words[::-1]
                for condition in CONDITIONS:
                    context, pair = tell(law, a, b, set(held), names, words, random.Random(order), condition)
                    cell = dict(law=law, n=n, k=k, world=wseed, naming=naming, condition=condition, words=list(words))
                    for s in held:
                        calls.append(dict(cell, question='held', state=names[s],
                                          messages=held_question(law, context, names[s], words[hidden]),
                                          truth=names[target[s]], copy=names[shown[s]]))
                    if condition != 'rule':
                        calls.append(dict(cell, question='rule', pair=pair, messages=rule_question(law, context, pair)))
            made += 1
    return calls


def answer(response, names):
    """The first place the response names, or None."""
    found = [(m.start(), name) for name in names for m in re.finditer(rf'\b{re.escape(name)}\b', response, re.I)]
    return min(found)[1] if found else None


def summarize(calls):
    groups = defaultdict(list)
    for c in calls:
        groups[(c['question'], c['n'], c['naming'], c['condition'])].append(c)
    out = []
    for (question, n, naming, condition), cs in sorted(groups.items()):
        row = dict(law=cs[0]['law'], question=question, n=n, naming=naming, condition=condition, calls=len(cs),
                   latent=mean(c['latent'] for c in cs))
        if question == 'held':
            row.update(accuracy=mean(c['answer'] == c['truth'] for c in cs),
                       copy=mean(c['answer'] == c['copy'] for c in cs), chance=round(1 / n, 4))
        else:
            words = Counter(c['response'].strip().strip('.').lower() for c in cs)
            row.update(named=mean(c['named'] for c in cs), answers=dict(words.most_common(3)))
        out.append(row)
    return out


def table(summary):
    sizes = sorted({r['n'] for r in summary})
    cell = {(r['question'], r['n'], r['naming'], r['condition']): r for r in summary}
    head = '                         N = ' + '  '.join(f'{n:>4}' for n in sizes)
    law = summary[0]['law']
    lines = [law, 'Held edge: accuracy', head]
    for naming in NAMINGS[law]:
        for condition in CONDITIONS:
            lines.append(f'  {naming:10} {condition:10}       ' + '  '.join(
                f"{cell[('held', n, naming, condition)]['accuracy']:>4.2f}" for n in sizes))
    lines += ['', 'Rule named', head]
    for naming in NAMINGS[law]:
        for condition in CONDITIONS[:2]:
            lines.append(f'  {naming:10} {condition:10}       ' + '  '.join(
                f"{cell[('rule', n, naming, condition)]['named']:>4.2f}" for n in sizes))
    lines += ['', 'Rule answers (most common, random order)']
    for naming in NAMINGS[law]:
        for n in sizes:
            lines.append(f"  {naming:10} N={n:<3} {cell[('rule', n, naming, 'random')]['answers']}")
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--law', choices=LAWS, default='inverse')
    parser.add_argument('--n', type=int, nargs='+', default=[4, 16, 32, 64])
    parser.add_argument('--worlds', type=int, default=25, help='worlds per size')
    parser.add_argument('--model', default='deepseek-v4p1-flash-1017')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=32)
    parser.add_argument('--show', action='store_true', help="print the first world's prompts and exit")
    args = parser.parse_args(argv)
    calls = plan(args.law, args.n, args.worlds, args.seed)
    if args.show:
        first = calls[0]
        for c in calls:
            if c['world'] == first['world'] and c['naming'] == 'invented' and c.get('state', first['state']) == first['state']:
                print(f"=== {c['condition']}, {c['question']} question (answer {c.get('truth', '-')}) ===\n"
                      f"{c['messages'][1]['content']}\n")
        return
    root = Path(__file__).resolve().parents[1]
    out = create(args.out, root / 'multihop')
    save_source(out, root / 'multihop', WORLD.parent.parent)
    write_json(out / 'config.json', dict(vars(args), out=str(out), world=str(WORLD), held_params=IMPLICIT,
                                         rule_params=RULE_PARAMS, judge=JUDGE))
    client = Client(Cache(CACHE), threads=args.threads)
    params = [IMPLICIT if c['question'] == 'held' else RULE_PARAMS for c in calls]
    for c, response in zip(calls, client.map([(args.model, c['messages'], p) for c, p in zip(calls, params)])):
        c.update(model=args.model, response=response['content'], latent=latent(response))
        if c['question'] == 'held':
            c['answer'] = answer(response['content'], LISTED.match(c['messages'][1]['content'])[1].split(', '))
    rules = [c for c in calls if c['question'] == 'rule']
    judge = {k: v for k, v in JUDGE.items() if k != 'model'}
    for c, response in zip(rules, client.map([(JUDGE['model'], judge_question(args.law, c['pair'], c['response']), judge)
                                              for c in rules])):
        c.update(verdict=response['content'], named=response['content'].strip().lower().startswith('yes'))
    with open(out / 'calls.jsonl', 'w') as f:
        for c in calls:
            f.write(json.dumps(c) + '\n')
    summary = summarize(calls)
    write_json(out / 'summary.json', summary)
    print(table(summary))


if __name__ == '__main__':
    main()
