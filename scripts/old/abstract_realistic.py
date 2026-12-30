"""Prompt only, with realistic invented names: `abstract` with names from realistic.py instead of syllables.

python abstract_realistic.py RUN MODEL DECOYS POOLS.json [--dry]
The chain and its decoys are told alike, as in `abstract`: names of each entity's kind, and every
year answer drawn from the run's answer years. Writes RUN/abstract-realistic/<model>/decoys-<n>/.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))
from multihop.abstract import answer, gold, show, summarize
from multihop.fireworks import Client
from multihop.probe import CACHE, ask, read_jsonl, slug, usable_chains
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache
from realistic import draw, kinds

run, model, n, pools = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))


def retell(chain, years, rng):
    pool = sorted(set(years)) if 'year' in chain['answer'] else None
    kind, used = kinds(chain['relations'])[:chain['k'] + (pool is None)], set()

    def tell():
        names = [draw(kd, rng, used, pools) for kd in kind]
        return names if pool is None else names + [pool.pop(rng.randrange(len(pool)))]

    told = [tell() for _ in range(n + 1)]
    facts = [f"The {RELATIONS[pid]['noun']} of {names[i]} is {show(names[i + 1])}."
             for names in told for i, pid in enumerate(chain['relations'])]
    rng.shuffle(facts)
    return dict(id=chain['id'], k=chain['k'], relations=chain['relations'], names=told[0], facts=facts,
                question=composed(chain['relations'], told[0][0]), answer=gold(told[0][-1]))


chains = usable_chains(run, model)
years = [c['answer']['year'] for c in read_jsonl(run / 'chains.jsonl') if 'year' in c['answer']]
told = [retell(c, years, random.Random(f"0:{c['id']}")) for c in chains]
if '--dry' in sys.argv:
    for k in (2, 4):
        t = next(t for t in told if t['k'] == k)
        print(ask(t['question'], t['facts'])[1]['content'], '\n-> gold:', t['answer'], '\n')
    sys.exit()
out = run / 'abstract-realistic' / slug(model) / f'decoys-{n}'
out.mkdir(parents=True, exist_ok=False)
(out / 'chains.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in told))
calls = answer(told, model, Client(Cache(CACHE), threads=16))
(out / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
summary = summarize(calls, chains)
(out / 'summary.json').write_text(json.dumps(dict(model=model, decoys=n, prompt=ask('{question}', ['{facts}']), **summary), indent=1))
print({k: (row['read'], row['accuracy']) for k, row in summary['by_k'].items()})
