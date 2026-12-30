"""Real decoy paths from the entity store: for each relation pattern of a run's chains, every path that
follows it under the dataset's rules (one value ever, entities with an article and min sitelinks, not
yet on the path), with each entity's name and sex (for realistic invented names). python gen_decoys.py STORE CHAINS OUT.json [--cap N]
"""
import json, random, sys
from pathlib import Path
from functools import lru_cache
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop.chains import usable
from multihop.names import sex
from multihop.relations import is_year
from multihop.wikidata import Cache

store_path, chains_path, out = sys.argv[1:4]
cap, bar = 3000, 40
store = Cache(store_path)
lookup = lru_cache(maxsize=None)(store.get)
patterns = sorted({tuple(json.loads(l)['relations']) for l in open(chains_path)})
starts = {}
paths, names, sexes = {}, {}, {}
for i, pattern in enumerate(patterns):
    first = pattern[0]
    if first not in starts:
        starts[first] = [q for q, n in store.get(f'pool:{first}') or [] if n >= bar]
    found = []
    for q in starts[first]:
        if not usable(lookup(q), bar):
            continue
        path = [q]
        for p in pattern:
            vs = (lookup(path[-1]) or {}).get('values', {}).get(p, [])
            if len(vs) != 1 or isinstance(vs[0], int) != is_year(p) or vs[0] in path:
                break
            if not isinstance(vs[0], int) and not usable(lookup(vs[0]), bar):
                break
            path.append(vs[0])
        else:
            found.append(path)
    random.Random(0).shuffle(found)
    paths['|'.join(pattern)] = found[:cap]
    for path in found[:cap]:
        for e in path:
            if not isinstance(e, int):
                names[e] = lookup(e)['enwiki']
                sexes[e] = sex(lookup(e))
    if i % 100 == 0:
        print(i, len(patterns), '|'.join(pattern), len(found), flush=True)
json.dump(dict(paths=paths, names=names, sexes=sexes), open(out, 'w'))
print('patterns', len(patterns), 'median paths', sorted(len(v) for v in paths.values())[len(paths) // 2])
