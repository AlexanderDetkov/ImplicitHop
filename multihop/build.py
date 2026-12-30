"""Build a chain set; python -m multihop.build STORE OUTPUT [options].

STORE is an entity store made from a Wikidata dump by `dump`, so a build sends no requests and
is fixed to the dump's date. Any item with a relation that leads on (not to a year or a place) and
at least `min_sitelinks` sitelinks can start a chain, and starts are drawn evenly over those
relations. Each round draws `walks` walks of every length still short of `per_length` chains under
the answer and ending caps, until all lengths are full or `rounds` run out. A walk through the same
entities as an earlier one is dropped, even by other relations (a father who is also the teacher).

Writes config.json, source/, chains.jsonl, edges.jsonl, entities.jsonl and summary.json.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random

from multihop.record import create, environment, save_source, write_json
from multihop import chains as chainlib
from multihop.relations import RELATIONS, ends
from multihop.wikidata import Cache

ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path, rows):
    with open(path, 'w') as f:
        f.writelines(json.dumps(row) + '\n' for row in rows)


def summarize(pools, tried, candidates, chains, edges):
    by_k = {}
    for k in sorted({c['k'] for c in chains}):
        cs = [c for c in chains if c['k'] == k]
        by_k[k] = dict(n=len(cs), walks=tried[k], candidates=sum(c['k'] == k for c in candidates),
                       repeated=sum(len(set(c['relations'])) < k for c in cs),
                       distinct_answers=len({chainlib.key(c['entities'][-1]) for c in cs}),
                       endings=Counter(RELATIONS[c['relations'][-1]]['noun'] for c in cs).most_common(),
                       top_answers=Counter(c['answer']['label'] for c in cs).most_common(5))
    return dict(starts={p: len(qs) for p, qs in pools.items()}, edges=len(edges), chains=by_k)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('store', help='entity store made by `dump`')
    parser.add_argument('output', type=Path)
    parser.add_argument('--min-sitelinks', type=int, default=40, help='popularity bar for every entity on a chain')
    parser.add_argument('--hops', type=int, default=6, help='chains of 1 to this many hops')
    parser.add_argument('--per-length', type=int, default=2000, help='chains kept of each length')
    parser.add_argument('--walks', type=int, default=2600, help='walks per short length per round')
    parser.add_argument('--rounds', type=int, default=500)
    parser.add_argument('--cap', type=float, default=0.02, help='max share of one answer among chains of a length')
    parser.add_argument('--ending-cap', type=float, default=0.2,
                        help='max share of one final relation among chains of a length')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    output = create(args.output, ROOT / 'multihop')
    save_source(output, ROOT / 'multihop')
    write_json(output / 'config.json', dict(vars(args), output=str(output), environment=environment(())))
    store, rng = Cache(args.store), random.Random(args.seed)
    lookup = lru_cache(maxsize=None)(store.get)
    select = lambda cs, r: chainlib.select(cs, args.per_length, args.cap, args.ending_cap, r)

    pools = {pid: [q for q, n in store.get(f'pool:{pid}') or [] if n >= args.min_sitelinks]
             for pid in RELATIONS if not ends(pid)}
    pools = {pid: qs for pid, qs in pools.items() if qs}
    candidates, seen, tried = [], set(), Counter()
    for r in range(1, args.rounds + 1):
        full = Counter(c['k'] for c in select([dict(c) for c in candidates], random.Random(0)))
        short = [k for k in range(1, args.hops + 1) if full[k] < args.per_length]
        print(f'round {r}: chains by length {dict(sorted(full.items()))}', flush=True)
        if not short:
            break
        for k in short:
            for qs in pools.values():
                for _ in range(args.walks // len(pools)):
                    tried[k] += 1
                    w = chainlib.walk(rng.choice(qs), k, lookup, rng, args.min_sitelinks)
                    if w and tuple(w['entities']) not in seen:
                        seen.add(tuple(w['entities']))
                        candidates.append(chainlib.chain(w, lookup))
    chains = select(candidates, rng)
    edges = chainlib.edges(chains, lookup)

    write_jsonl(output / 'chains.jsonl', chains)
    write_jsonl(output / 'edges.jsonl', edges)
    used = sorted({e for c in chains for e in c['entities'] if not isinstance(e, int)})
    write_jsonl(output / 'entities.jsonl', [lookup(q) for q in used])
    summary = summarize(pools, tried, candidates, chains, edges)
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
