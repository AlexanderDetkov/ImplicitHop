"""How far into each chain a model composes: every prefix of the chain asked as its own composed question.

python prefixes.py RUN DECOYS MODEL [MODEL ...]

For each chain of the Wikidata figure (read in both in-context versions, k = 3..6), the first j
relations from the same start are asked for j = 2..k-1 ("Who is the father of the father of X?"
for the third entity), in each condition and over the same prompt: invented names
(abstract-names-v2), memory (no facts), and real names (abstract-real-store). Prefix 1 is the
chain's first hop, answered correctly by selection, and prefix k is the composed question already
asked. Reasoning off, as everywhere.
Writes RUN/prefixes/<model>/{context,memory,both}.jsonl.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop import chains as chainlib
from multihop.abstract import gold
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, ask, grade, read_jsonl, slug
from multihop.relations import composed
from multihop.wikidata import Cache

run, decoys, models = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
records = {e['id']: e for e in read_jsonl(run / 'entities.jsonl')}
chains = {c['id']: c for c in read_jsonl(run / 'chains.jsonl')}
client = Client(Cache(CACHE), threads=16)


def told(path):
    return {t['id']: t for t in read_jsonl(path / 'chains.jsonl')}


def composed_calls(path):
    return {c['chain']: c for c in read_jsonl(path / 'calls.jsonl') if c.get('hop') is None}


for model in models:
    paths = {'context': run / f'abstract-names-v2/{slug(model)}/decoys-{decoys}',
             'both': run / f'abstract-real-store/{slug(model)}/decoys-{decoys}'}
    ctx, both = composed_calls(paths['context']), composed_calls(paths['both'])
    ids = [i for i in both if both[i]['read'] and ctx[i]['read'] and 3 <= ctx[i]['k'] <= 6]
    invented, real = told(paths['context']), told(paths['both'])
    out = run / 'prefixes' / slug(model)
    out.mkdir(parents=True, exist_ok=True)
    for cond in ('context', 'memory', 'both'):
        calls, golds, prompts = [], [], []
        for i in ids:
            c = chains[i]
            for j in range(2, c['k']):
                if cond == 'context':
                    t = invented[i]
                    question, answer, facts = composed(c['relations'][:j], t['names'][0]), gold(t['names'][j]), t['facts']
                else:
                    question, answer = composed(c['relations'][:j], c['start']['name']), chainlib.answer(c['entities'][j], records.get)
                    facts = real[i]['facts'] if cond == 'both' else ()
                calls.append(dict(chain=i, k=c['k'], prefix=j, question=question))
                golds.append(answer)
                prompts.append(ask(question, facts))
        for call, r in zip(calls, client.map([(model, p, IMPLICIT) for p in prompts])):
            call.update(response=r['content'], latent=latent(r))
        grade(calls, golds, client)
        (out / f'{cond}.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
        print(model, cond, len(calls), 'prefixes;', round(sum(c['correct'] for c in calls) / len(calls), 3), 'correct',
              flush=True)
