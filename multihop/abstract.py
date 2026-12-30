"""In-context version of a run's chains; python -m multihop.abstract RUN [options].

Every chain is retold with invented, realistic names (see `names`), so no hop can be recalled
from pretraining, and its one-hop facts are given in the prompt as "The {noun} of {subject} is
{object}." The prompt also holds `decoys` chains with the same relations and other invented names,
all facts shuffled together. With no decoys the answer is the only fact of the final relation;
with them, only following the chain from the named start finds it. A chain keeps its invented
names at every decoy count. The chain and its decoys are made alike: the same kind of name at
every position, and every year answer drawn at random from `names.YEARS`, so only the named start
tells the chain apart.

Only the model's usable chains are retold (see `probe`), so the comparison with `evaluate` is on
the same chains. Each hop is asked over the same facts, in the chains' own wording, and a chain is
`read` when every hop is answered correctly; accuracy is on read chains. The chain is asked as one
composed question. Everything runs with reasoning off, as in `evaluate`.

Writes abstract/<model>/decoys-<n>/config.json, chains.jsonl, calls.jsonl and summary.json.
"""
import argparse
import json
from pathlib import Path
import random

from multihop.record import write_json
from multihop import evaluate
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.grading import normalize
from multihop.names import YEARS, draw, kinds, sex
from multihop.probe import CACHE, ask, grade, mean, read_jsonl, slug, usable_chains
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache

def show(value):
    return f'{-value} BC' if isinstance(value, int) and value < 0 else str(value)


def gold(value):
    return dict(year=value) if isinstance(value, int) else dict(label=value, forms=[normalize(value)])


def retell(chain, decoys, kind, rng, pools):
    """The chain with invented names, and its facts shuffled with those of `decoys` look-alike chains.

    `kind` is the kind of name for each entity (`names.kinds`). The chain and its decoys are told
    alike: every name is drawn for the same kind and every year from YEARS, so only the named start
    tells the chain apart.
    """
    years, used = list(YEARS), set()

    def tell():
        return [years.pop(rng.randrange(len(years))) if k == 'year' else draw(k, rng, used, pools) for k in kind]

    told = [tell() for _ in range(decoys + 1)]
    facts = [f"The {RELATIONS[pid]['noun']} of {names[i]} is {show(names[i + 1])}."
             for names in told for i, pid in enumerate(chain['relations'])]
    rng.shuffle(facts)
    return dict(id=chain['id'], k=chain['k'], relations=chain['relations'], names=told[0], facts=facts,
                question=composed(chain['relations'], told[0][0]), answer=gold(told[0][-1]))


def summarize(calls, chains):
    asked = [c for c in calls if c['hop'] is None]
    summary = evaluate.summarize([c for c in asked if c['read']], chains)
    for row in summary['by_k'].values():
        row['read'] = row.pop('usable')
    return dict(summary, latent_violations=sum(not c['latent'] for c in calls),
                hop_accuracy=mean(c['correct'] for c in calls if c['hop'] is not None))


def answer(told, model, client):
    """Ask every hop and the composed chain, each over the chain's own facts."""
    calls, golds, facts = [], [], {t['id']: t['facts'] for t in told}
    for t in told:
        for i, pid in enumerate(t['relations']):
            calls.append(dict(chain=t['id'], k=t['k'], hop=i, question=composed([pid], t['names'][i])))
            golds.append(gold(t['names'][i + 1]))
        calls.append(dict(chain=t['id'], k=t['k'], hop=None, last=t['relations'][-1],
                          repeated=len(set(t['relations'])) < t['k'], question=t['question']))
        golds.append(t['answer'])
    responses = client.map([(model, ask(c['question'], facts[c['chain']]), IMPLICIT) for c in calls])
    for c, r in zip(calls, responses):
        c.update(response=r['content'], latent=latent(r))
    grade(calls, golds, client)
    read = {}
    for c in calls:
        if c['hop'] is not None:
            read[c['chain']] = read.get(c['chain'], True) and c['correct']
    for c in calls:
        if c['hop'] is None:
            c['read'] = read[c['chain']]
    return calls


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--model', default='deepseek-v4p1-flash-1017')
    parser.add_argument('--decoys', type=int, nargs='+', default=[4],
                        help='look-alike chains mixed into each prompt; one output per value')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--names', type=Path, help='name pools from `names` (default RUN/names.json); '
                        'runs/names-v2.json has the 222 surnames that 16 or more decoys need')
    parser.add_argument('--out', type=Path, help='output directory (default RUN/abstract)')
    args = parser.parse_args(argv)
    names, root = args.names or args.run / 'names.json', args.out or args.run / 'abstract'
    outs = {n: root / slug(args.model) / f'decoys-{n}' for n in args.decoys}
    for out in outs.values():
        out.mkdir(parents=True, exist_ok=False)
    chains = usable_chains(args.run, args.model)
    if not names.exists():
        parser.error(f'no names for {args.run}: run python -m multihop.names STORE {args.run}')
    pools = json.loads(names.read_text())
    sexes = {e['id']: sex(e) for e in read_jsonl(args.run / 'entities.jsonl')}
    client = Client(Cache(CACHE), threads=args.threads)
    for n, out in outs.items():
        write_json(out / 'config.json', dict(vars(args), decoys=n, run=str(args.run), names=str(names),
                                             out=str(root), params=IMPLICIT,
                                             prompt=ask('{question}', ['{facts}'])))
        # Each chain draws from its own generator, so its invented names are the same at every decoy count.
        told = [retell(c, n, kinds(c['relations'], [sexes.get(e) for e in c['entities']]),
                       random.Random(f"{args.seed}:{c['id']}"), pools) for c in chains]
        with open(out / 'chains.jsonl', 'w') as f:
            f.writelines(json.dumps(t) + '\n' for t in told)
        calls = answer(told, args.model, client)
        with open(out / 'calls.jsonl', 'w') as f:
            f.writelines(json.dumps(c) + '\n' for c in calls)
        summary = summarize(calls, chains)
        write_json(out / 'summary.json', dict(model=args.model, decoys=n, **summary))
        print(f'decoys {n:2d} | accuracy by k on read chains:',
              {k: (row['read'], row['accuracy']) for k, row in summary['by_k'].items()}, flush=True)


if __name__ == '__main__':
    main()
