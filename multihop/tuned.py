"""Tests of a fine-tuned model; python -m multihop.tuned FT [--decoys N].

FT is a `finetune` output; the tuned model is its base model plus FT/adapter. Every trained fact is
asked as a one-hop question in the chains' wording, which was never trained, and a chain is usable
when the tuned model knows all its trained hops. Each chain is asked its composed question, with
reasoning off and the prompt of every test, in the conditions of its group:
- weights: `weights`, with no facts in the prompt; `prompt`, its facts in the prompt of the base
  model, with `decoys` look-alike chains as in `abstract`; `both`, the same prompt to the tuned model;
- together and ordered: as weights, named after the group with no facts in the prompt;
- weights-prompt and prompt-weights: the hops not trained in the prompt, with `decoys` look-alike
  stretches of the same relations;
- weights-memory: `weights-memory`, with no facts in the prompt; `memory`, the hops after the trained
  one asked from the real bridge, of the tuned model, and `memory-base`, the same of the base model.
In a prompt condition each prompt hop is also asked over the same facts, and a chain counts only if
every one is answered (`read`). Decoys are named like the chain, kind by kind, from names no trained
chain uses, no surname, title or town repeats within a prompt, and every year in a prompt differs,
so only the named start tells the chain apart.

Writes FT/tests/calls.jsonl, prompts.jsonl and summary.json.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from multihop.abstract import show
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.names import YEARS, draw
from multihop.probe import CACHE, ask, grade, mean, read_jsonl
from multihop.record import write_json
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache


def stretch(told, a, b, decoys, rng, pools, taken, keys):
    """The facts of hops a to b - 1 of a retold chain and of `decoys` look-alike stretches, shuffled."""
    names, kind = told['names'], told['kinds']
    used, taken = {keys[n] for n in names[a:b + 1] if not isinstance(n, int)}, set(taken)
    years = [y for y in YEARS if y != names[b]]
    stretches = [names[a:b + 1]] + [[years.pop(rng.randrange(len(years))) if kd == 'year'
                                     else draw(kd, rng, used, pools, taken) for kd in kind[a:b + 1]]
                                    for _ in range(decoys)]
    facts = [f"The {RELATIONS[p]['noun']} of {ns[i]} is {show(ns[i + 1])}."
             for ns in stretches for i, p in enumerate(told['relations'][a:b])]
    rng.shuffle(facts)
    return facts


def plan(told, decoys, rng, pools, keys):
    """(calls, golds, prompts): every question of every chain, each with the model role that answers it."""
    taken = {n for t in told for n in t['names'] if not isinstance(n, int)}
    calls, golds, prompts = [], [], []

    def add(t, condition, model, question, gold, hop=None):
        calls.append(dict(chain=t['id'], k=t['k'], group=t['group'], condition=condition, model=model, hop=hop,
                          question=question))
        golds.append(gold)

    def prompted(t, conditions, a, b):
        facts = stretch(t, a, b, decoys, rng, pools, taken, keys)
        for condition, model in conditions:
            prompts.append(dict(chain=t['id'], condition=condition, facts=facts))
            add(t, condition, model, t['question'], t['answer'])
            for i in range(a, b):
                add(t, condition, model, composed([t['relations'][i]], t['names'][i]), t['golds'][i], hop=i)

    for t in told:
        for i in t['trained']:
            add(t, 'probe', 'tuned', composed([t['relations'][i]], t['names'][i]), t['golds'][i], hop=i)
        if t['group'] in ('weights', 'together', 'ordered'):
            add(t, t['group'], 'tuned', t['question'], t['answer'])
            prompted(t, [('prompt', 'base'), ('both', 'tuned')], 0, t['k'])
        elif t['group'] == 'weights-prompt':
            prompted(t, [('weights-prompt', 'tuned')], t['m'], t['k'])
        elif t['group'] == 'prompt-weights':
            prompted(t, [('prompt-weights', 'tuned')], 0, t['m'])
        else:
            add(t, 'weights-memory', 'tuned', t['question'], t['answer'])
            for condition, model in (('memory', 'tuned'), ('memory-base', 'base')):
                add(t, condition, model, composed(t['relations'][1:], t['names'][1]), t['answer'])
    return calls, golds, prompts


def summarize(calls):
    """Accuracy by condition and length on usable chains (read, in a prompt condition), and matched comparisons."""
    usable, read = defaultdict(lambda: True), defaultdict(lambda: True)
    for c in calls:
        if c['condition'] == 'probe':
            usable[c['chain']] &= c['correct']
        elif c['hop'] is not None:
            read[c['chain'], c['condition']] &= c['correct']
    asked = [c for c in calls if c['condition'] != 'probe' and c['hop'] is None]
    for c in asked:
        c.update(usable=usable[c['chain']], read=read[c['chain'], c['condition']])
    counted = defaultdict(list)
    for c in asked:
        if c['usable'] and c['read']:
            counted[c['condition'], c['k']].append(c['correct'])
    by_condition = defaultdict(dict)
    for (condition, k), xs in sorted(counted.items()):
        by_condition[condition][k] = dict(n=len(xs), accuracy=mean(xs))

    def matched(conditions):
        rows = defaultdict(dict)
        for c in asked:
            if c['condition'] in conditions:
                rows[c['chain']][c['condition']] = c
        rows = [r for r in rows.values()
                if len(r) == len(conditions) and all(c['usable'] and c['read'] for c in r.values())]
        return {k: dict(n=sum(next(iter(r.values()))['k'] == k for r in rows),
                        **{cd: mean(r[cd]['correct'] for r in rows if r[cd]['k'] == k) for cd in conditions})
                for k in sorted({next(iter(r.values()))['k'] for r in rows})}

    probes = [c for c in calls if c['condition'] == 'probe']
    groups = sorted({c['group'] for c in calls})
    return dict(known=mean(c['correct'] for c in probes),
                known_by_group={g: mean(c['correct'] for c in probes if c['group'] == g) for g in groups},
                usable_by_group={g: mean(usable[ch] for ch in {c['chain'] for c in probes if c['group'] == g})
                                 for g in groups},
                latent_violations=sum(not c['latent'] for c in calls),
                by_condition=by_condition,
                weights_vs_prompt=matched(('weights', 'prompt', 'both')),
                together_vs_prompt=matched(('together', 'prompt', 'both')),
                ordered_vs_prompt=matched(('ordered', 'prompt', 'both')),
                weights_memory=matched(('weights-memory', 'memory', 'memory-base')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ft', type=Path)
    parser.add_argument('--decoys', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args(argv)
    out = args.ft / 'tests'
    out.mkdir(exist_ok=False)
    config = json.loads((args.ft / 'config.json').read_text())
    models = dict(base=config['model'], tuned=f"{config['model']}+{(args.ft / 'adapter').resolve()}")
    pools = json.loads((args.ft / 'names.json').read_text())
    keys = {name: key for pool in pools.values() for name, key in pool}
    told = read_jsonl(args.ft / 'chains.jsonl')
    calls, golds, prompts = plan(told, args.decoys, random.Random(args.seed), pools, keys)
    facts = {(p['chain'], p['condition']): p['facts'] for p in prompts}
    client = Client(Cache(CACHE), threads=args.threads)
    responses = client.map([(models[c['model']], ask(c['question'], facts.get((c['chain'], c['condition']), ())),
                             IMPLICIT) for c in calls])
    for c, r in zip(calls, responses):
        c.update(response=r['content'], latent=latent(r))
    grade(calls, golds, client)
    summary = summarize(calls)
    with open(out / 'calls.jsonl', 'w') as f:
        f.writelines(json.dumps(c) + '\n' for c in calls)
    with open(out / 'prompts.jsonl', 'w') as f:
        f.writelines(json.dumps(p) + '\n' for p in prompts)
    write_json(out / 'summary.json', dict(vars(args), ft=str(args.ft), models=models,
                                          prompt=ask('{question}', ['{facts}']), **summary))
    print(json.dumps({k: summary[k] for k in ('known', 'usable_by_group', 'weights_vs_prompt', 'weights_memory')},
                     indent=1), flush=True)


if __name__ == '__main__':
    main()
