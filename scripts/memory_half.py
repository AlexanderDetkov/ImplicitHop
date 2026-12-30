"""The memory half of each mixed chain asked alone, from the real bridge, with no facts in the prompt.

python memory_half.py RUN FULL_RUN MODEL DECOYS
"What is the birthplace of the teacher of Pierre Méchain?" for the mixed chain that starts with an
invented name and reaches Pierre Méchain in the prompt. Only chains with 2+ memory hops (k >= 3) are
asked: one memory hop is a known fact. Writes RUN/mixed/<model>/decoys-<n>/memory-half.jsonl.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, ask, grade, read_jsonl, slug
from multihop.relations import composed
from multihop.wikidata import Cache

run, full, model, n = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
out = run / 'mixed' / slug(model) / f'decoys-{n}'
records = {e['id']: e for e in read_jsonl(full / 'entities.jsonl')}
told = [t for t in read_jsonl(out / 'chains.jsonl') if t['k'] - t['m'] >= 2]
calls = [dict(chain=t['id'], k=t['k'], m=t['m'], question=composed(t['relations'][t['m']:], records[t['entities'][t['m']]]['enwiki']))
         for t in told]
client = Client(Cache(CACHE), threads=16)
for c, r in zip(calls, client.map([(model, ask(c['question']), IMPLICIT) for c in calls])):
    c.update(response=r['content'], latent=latent(r))
grade(calls, [t['answer'] for t in told], client)
(out / 'memory-half.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
print({k: f"{sum(c['correct'] for c in calls if c['k'] == k)}/{sum(c['k'] == k for c in calls)}" for k in range(3, 7)})
