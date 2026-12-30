"""Checks on a built run: mix of relations, family lines, reuse, odd types, leaks; python inspect_run.py RUN."""
import json, random, re, sys
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop.relations import RELATIONS
from multihop.grading import forms, normalize

run = sys.argv[1]
ents = {e['id']: e for e in map(json.loads, open(f'{run}/entities.jsonl'))}
cs = list(map(json.loads, open(f'{run}/chains.jsonl')))
summary = json.load(open(f'{run}/summary.json'))
FAM = {'P22', 'P25', 'P26'}
ODD = {'Q3863': 'asteroid', 'Q20643955': 'biblical', 'Q11688446': 'Roman deity', 'Q22988604': 'Greek myth',
       'Q15632617': 'fictional human', 'Q15773347': 'fictional character', 'Q178885': 'deity', 'Q4271324': 'mythical'}
name = lambda e: str(e) if isinstance(e, int) else ents[e]['enwiki']
types = lambda e: set() if isinstance(e, int) else set(ents[e]['values'].get('P31', []))

print('edges', summary['edges'])
print('k  n     cand  family  father-hops  starts  top-mid-entity          dup-paths  odd-types  year<0')
for k in range(1, 7):
    ck = [c for c in cs if c['k'] == k]
    fam = sum(sum(p in FAM for p in c['relations']) * 2 >= k and k > 1 for c in ck)
    hops = [p for c in ck for p in c['relations']]
    mid = Counter(e for c in ck for e in set(c['entities'][1:-1]) if not isinstance(e, int)).most_common(1)
    dup = sum(n for n in Counter(tuple(map(str, c['entities'])) for c in ck).values() if n > 1)
    odd = sum(any(types(e) & ODD.keys() for e in c['entities']) for c in ck)
    neg = sum(isinstance(c['entities'][-1], int) and c['entities'][-1] < 0 for c in ck)
    top = f"{name(mid[0][0])[:18]} {mid[0][1] / len(ck):.2f}" if mid else '-'
    print(f"{k}  {len(ck):4d}  {summary['chains'][str(k)]['candidates']:5d}  {fam / len(ck):.2f}    "
          f"{sum(p == 'P22' for p in hops) / len(hops):.2f}         {len({c['entities'][0] for c in ck}):5d}   "
          f"{top:22s}  {dup:5d}      {odd:5d}      {neg}")

print('\nrelations: facts in edges.jsonl')
es = list(map(json.loads, open(f'{run}/edges.jsonl')))
print('  ', ', '.join(f"{RELATIONS.get(p, {}).get('noun', p)} {n}" for p, n in Counter(e['relation'] for e in es).most_common()))

print('\nodd types touched:', Counter(ODD[t] for c in cs for e in c['entities'] for t in types(e) & ODD.keys()).most_common())

# A later entity named in any earlier entity's name (University of Vienna -> Vienna), not only the start's.
leaks = []
for c in cs:
    es_ = c['entities']
    for j in range(1, len(es_)):
        if isinstance(es_[j], int):
            continue
        fs = [f for f in forms(ents[es_[j]]) if len(f) >= 4]
        for i in range(1, j):
            if isinstance(es_[i], int):
                continue
            nm = f" {normalize(ents[es_[i]]['enwiki'])} "
            if any(f' {f} ' in nm for f in fs):
                leaks.append((c['id'], name(es_[i]), name(es_[j])))
                break
print(f'\nlater entity named in an earlier non-start entity: {len({l[0] for l in leaks})} chains; e.g.',
      Counter((a, b) for _, a, b in leaks).most_common(8))

rng = random.Random(0)
for k in range(1, 7):
    print(f'\n=== k={k} sample')
    for c in rng.sample([c for c in cs if c['k'] == k], 12):
        print(f"{c['id']}  " + ' '.join([name(c['entities'][0])] + [f"-{RELATIONS.get(p, {}).get('noun', p)}-> {name(e)}"
                                                                     for p, e in zip(c['relations'], c['entities'][1:])]))
