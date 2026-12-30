"""Half in the prompt, half in memory: the first k // 2 hops are given as facts, the rest must be recalled.

python mixed_context.py RUN FULL_RUN MODEL DECOYS STORE_PATHS.json [--dry]

The chain's first k // 2 entities get invented, realistic names (`names`, from RUN/names.json) and its first k // 2 facts go in the prompt; the
entity they lead to (the bridge) keeps its real name, and the rest of the chain is not in the prompt.
"What is the birth year of the creator of The Shattered Mirror?" with "The creator of The Shattered
Mirror is Tina Fey." in the prompt. Decoys are real paths with the same relations (from gen_decoys.py), sharing no
entity with the chain or each other and ending in a different answer, told the same way: invented
names, of each decoy entity's own kind, up to a real bridge. A chain without enough decoys is skipped. Each prompt hop is asked over the
same facts; the memory hops are known by the probe (usable chains). Accuracy is on chains whose prompt
hops are all read. Writes RUN/mixed/<model>/decoys-<n>/{chains,calls}.jsonl and summary.json.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop import chains as chainlib
from multihop.abstract import gold
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.names import draw, kinds, sex
from multihop.probe import CACHE, ask, grade, read_jsonl, slug, usable_chains
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache

run, full, model, n, walked = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
records = {e['id']: e for e in read_jsonl(full / 'entities.jsonl')}
data = json.load(open(walked))
paths = {tuple(key.split('|')): [tuple(p) for p in ps] for key, ps in data['paths'].items()}
title = lambda q: records[q]['enwiki'] if q in records else data['names'][q]
sexes = {q: sex(r) for q, r in records.items()} | data['sexes']
pools = json.loads((run / 'names.json').read_text())


def tell(chain, rng):
    m = chain['k'] // 2
    told, used, ends = [tuple(chain['entities'])], set(map(str, chain['entities'])), {str(chain['entities'][-1])}
    pool = list(paths.get(tuple(chain['relations']), []))
    rng.shuffle(pool)
    for path in pool:
        if len(told) == n + 1:
            break
        if not set(map(str, path)) & used and str(path[-1]) not in ends:
            told.append(path); used |= set(map(str, path)); ends.add(str(path[-1]))
    if len(told) < n + 1:
        return None
    taken = set()
    names = [[draw(kd, rng, taken, pools) for kd in kinds(chain['relations'], [sexes.get(e) for e in es])[:m]]
             + [title(es[m])] for es in told]
    facts = [f"The {RELATIONS[p]['noun']} of {ns[i]} is {ns[i + 1]}." for ns in names for i, p in enumerate(chain['relations'][:m])]
    rng.shuffle(facts)
    return dict(id=chain['id'], k=chain['k'], m=m, relations=chain['relations'], entities=chain['entities'],
                names=names[0], facts=facts, question=composed(chain['relations'], names[0][0]), answer=chain['answer'])


chains = [c for c in usable_chains(run, model) if c['k'] >= 2]
told = [t for c in chains if (t := tell(c, random.Random(f"0:{c['id']}")))]
if '--dry' in sys.argv:
    for k in (2, 4, 5):
        t = next(t for t in told if t['k'] == k)
        print(ask(t['question'], t['facts'])[1]['content'], '\n-> gold:', t['answer']['label'], '\n')
    print({k: (sum(c['k'] == k for c in chains), sum(t['k'] == k for t in told)) for k in range(2, 7)})
    sys.exit()
calls, golds = [], []
for t in told:
    for i in range(t['m']):
        calls.append(dict(chain=t['id'], k=t['k'], hop=i, question=composed([t['relations'][i]], t['names'][i])))
        golds.append(gold(t['names'][i + 1]) if i + 1 < t['m'] else chainlib.answer(t['entities'][t['m']], records.get))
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
out = run / 'mixed' / slug(model) / f'decoys-{n}'
out.mkdir(parents=True, exist_ok=False)
(out / 'chains.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in told))
(out / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
by_k = {}
for k in range(2, 7):
    comp = [c for c in calls if c['hop'] is None and c['k'] == k]
    rd = [c for c in comp if c['read']]
    by_k[k] = dict(usable=sum(c['k'] == k for c in chains), told=len(comp), read=len(rd),
                   accuracy=round(sum(c['correct'] for c in rd) / len(rd), 4) if rd else None)
summary = dict(model=model, decoys=n, prompt=ask('{question}', ['{facts}']), by_k=by_k,
               hop_accuracy=round(sum(c['correct'] for c in calls if c['hop'] is not None) / max(1, sum(c['hop'] is not None for c in calls)), 4),
               latent_violations=sum(not c['latent'] for c in calls))
(out / 'summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(by_k))
