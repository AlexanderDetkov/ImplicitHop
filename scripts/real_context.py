"""In-context with real names: the chain's true facts plus real decoy chains with the same relations.

python real_context.py RUN FULL_RUN MODEL DECOYS [STORE_PATHS.json]

With STORE_PATHS.json (from gen_decoys.py), decoys are drawn from real paths walked in the store instead.

Decoys are stretches of FULL_RUN's chains (tested or not) with the chain's relations, sharing no
entity with the chain or each other and ending in a different answer. A chain without enough decoys
is skipped. Every fact is true; names are Wikipedia titles, as in the composed question. Each hop
is asked over the same facts, then the composed question, as in `abstract`.
Writes RUN/abstract-real/<model>/decoys-<n>/{chains,calls}.jsonl and summary.json.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop import chains as chainlib
from multihop.abstract import show
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, ask, grade, read_jsonl, slug, usable_chains
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache

run, full, model, n = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
records = {e['id']: e for e in read_jsonl(full / 'entities.jsonl')}
lookup = records.get
name = lambda v: show(v) if isinstance(v, int) else records[v]['enwiki']

stretches = defaultdict(set)
walked = next((a for a in sys.argv[5:] if a.endswith('.json')), None)
if walked:
    data = json.load(open(walked))
    stretches.update({tuple(key.split('|')): {tuple(p) for p in ps} for key, ps in data['paths'].items()})
    titles = data['names']
    name = lambda v: show(v) if isinstance(v, int) else (records[v]['enwiki'] if v in records else titles[v])
for c in ([] if walked else read_jsonl(full / 'chains.jsonl')):
    es, rs = c['entities'], c['relations']
    for i in range(len(rs)):
        for j in range(i + 1, len(rs) + 1):
            stretches[tuple(rs[i:j])].add(tuple(es[i:j + 1]))


def tell(chain, rng):
    taken, ends, told = set(map(str, chain['entities'])), {str(chain['entities'][-1])}, [chain['entities']]
    pool = sorted(stretches[tuple(chain['relations'])], key=str)
    rng.shuffle(pool)
    for path in pool:
        if len(told) == n + 1:
            break
        if not set(map(str, path)) & taken and str(path[-1]) not in ends:
            told.append(list(path)); taken |= set(map(str, path)); ends.add(str(path[-1]))
    if len(told) < n + 1:
        return None
    facts = [f"The {RELATIONS[p]['noun']} of {name(es[i])} is {name(es[i + 1])}."
             for es in told for i, p in enumerate(chain['relations'])]
    rng.shuffle(facts)
    return dict(id=chain['id'], k=chain['k'], relations=chain['relations'], entities=chain['entities'],
                facts=facts, question=chain['question'], answer=chain['answer'])


chains = usable_chains(run, model)
told = [t for c in chains if (t := tell(c, random.Random(f"0:{c['id']}")))]
if '--dry' in sys.argv:
    for t in [t for t in told if t['k'] == 2][:1] + [t for t in told if t['k'] == 3][:1]:
        print(ask(t['question'], t['facts'])[1]['content'], '\n-> gold:', t['answer']['label'], '\n')
    print({k: (sum(c['k'] == k for c in chains), sum(t['k'] == k for t in told)) for k in range(1, 7)})
    sys.exit()
calls, golds = [], []
for t in told:
    for i, p in enumerate(t['relations']):
        calls.append(dict(chain=t['id'], k=t['k'], hop=i, question=composed([p], name(t['entities'][i]))))
        golds.append(chainlib.answer(t['entities'][i + 1], lookup))
    calls.append(dict(chain=t['id'], k=t['k'], hop=None, question=t['question']))
    golds.append(t['answer'])
facts = {t['id']: t['facts'] for t in told}
client = Client(Cache(CACHE), threads=16)
for c, r in zip(calls, client.map([(model, ask(c['question'], facts[c['chain']]), IMPLICIT) for c in calls])):
    c.update(response=r['content'], latent=latent(r))
grade(calls, golds, client)
read = defaultdict(lambda: True)
for c in calls:
    if c['hop'] is not None:
        read[c['chain']] &= c['correct']
for c in calls:
    if c['hop'] is None:
        c['read'] = read[c['chain']]
out = run / ('abstract-real-store' if walked else 'abstract-real') / slug(model) / f'decoys-{n}'
out.mkdir(parents=True, exist_ok=False)
(out / 'chains.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in told))
(out / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
by_k = {}
for k in range(1, 7):
    comp = [c for c in calls if c['hop'] is None and c['k'] == k]
    rd = [c for c in comp if c['read']]
    by_k[k] = dict(usable=sum(c['k'] == k for c in chains), told=len(comp), read=len(rd),
                   accuracy=round(sum(c['correct'] for c in rd) / len(rd), 4) if rd else None)
summary = dict(model=model, decoys=n, prompt=ask('{question}', ['{facts}']), by_k=by_k,
               hop_accuracy=round(sum(c['correct'] for c in calls if c['hop'] is not None) / max(1, sum(c['hop'] is not None for c in calls)), 4),
               latent_violations=sum(not c['latent'] for c in calls))
(out / 'summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(by_k))
