"""Print chains readably: start -[relation]-> entity ... ; python showchains.py RUN K N [SEED]."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop.relations import RELATIONS
run, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ents = {e['id']: e for e in map(json.loads, open(f'{run}/entities.jsonl'))}
cs = [c for c in map(json.loads, open(f'{run}/chains.jsonl')) if c['k'] == k]
for c in random.Random(seed).sample(cs, n):
    parts = [ents[c['entities'][0]]['enwiki']]
    for p, e in zip(c['relations'], c['entities'][1:]):
        name = str(e) if isinstance(e, int) else f"{ents[e]['enwiki']} ({ents[e]['sitelinks']})"
        parts.append(f"-{RELATIONS[p]['noun']}-> {name}")
    print(f"{c['id']}  " + ' '.join(parts))
