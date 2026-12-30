"""Implicit k-hop evaluation; python -m multihop.evaluate RUN [--model M].

Only usable chains are asked: chains whose every fact the model knows, by its probe, so a miss is
a failure to compose, not to recall. Each is asked as one composed question with reasoning off and
an answer-only prompt. Accuracy by length is also split by whether a relation repeats (the father
of the father of ...) and by the chain's final relation. Run the probe for the model first.

Writes evaluations/<model>/calls.jsonl and summary.json.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from multihop.record import write_json
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, ask, grade, mean, read_jsonl, slug, usable_chains
from multihop.relations import RELATIONS
from multihop.wikidata import Cache


def summarize(calls, chains):
    """Accuracy by length on the asked (usable) chains, out of all the run's chains."""
    by_k = {}
    for k in sorted({c['k'] for c in chains}):
        cs = [c for c in calls if c['k'] == k]
        kinds, endings = defaultdict(list), defaultdict(list)
        for c in cs:
            kinds['repeated' if c['repeated'] else 'distinct'].append(c['correct'])
            endings[RELATIONS[c['last']]['noun']].append(c['correct'])
        by_k[k] = dict(chains=sum(c['k'] == k for c in chains), usable=len(cs), accuracy=mean(c['correct'] for c in cs),
                       by_relations={s: dict(n=len(v), accuracy=mean(v)) for s, v in sorted(kinds.items())},
                       by_ending={e: dict(n=len(v), accuracy=mean(v)) for e, v in sorted(endings.items())})
    return dict(latent_violations=sum(not c['latent'] for c in calls), by_k=by_k)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--model', default='deepseek-v4p1-flash-1017')
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args(argv)
    chains, usable = read_jsonl(args.run / 'chains.jsonl'), usable_chains(args.run, args.model)
    out = args.run / 'evaluations' / slug(args.model)
    out.mkdir(parents=True, exist_ok=False)
    client = Client(Cache(CACHE), threads=args.threads)
    responses = client.map([(args.model, ask(c['question']), IMPLICIT) for c in usable])
    calls = [dict(chain=c['id'], k=c['k'], last=c['relations'][-1], repeated=len(set(c['relations'])) < c['k'],
                  question=c['question'], response=r['content'], latent=latent(r))
             for c, r in zip(usable, responses)]
    grade(calls, [c['answer'] for c in usable], client)
    with open(out / 'calls.jsonl', 'w') as f:
        f.writelines(json.dumps(c) + '\n' for c in calls)
    summary = summarize(calls, chains)
    write_json(out / 'summary.json', dict(model=args.model, params=IMPLICIT, prompt=ask('{question}'), **summary))
    print(args.model, {k: (v['usable'], v['accuracy']) for k, v in summary['by_k'].items()}, flush=True)


if __name__ == '__main__':
    main()
