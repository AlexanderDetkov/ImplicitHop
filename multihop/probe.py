"""One-hop knowledge check; python -m multihop.probe RUN --models M [M ...].

Each distinct fact on the run's chains is asked once, as the one-hop question in the chains' own
wording ("Who is the director of Gattaca?"), with reasoning off, and is `known` when the answer is
correct. A chain is `usable` for a model when it knows all the chain's facts; only usable chains
are asked as composed questions. `all_known` by length is the share of usable chains, and
`independent` is q^k, that share if each fact were known independently at the mean rate q.

Writes probes/<model>/calls.jsonl and probes/<model>/summary.json.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from multihop.record import write_json
from multihop.chains import hops
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.grading import exact, judge_messages, verdict, year_of
from multihop.relations import composed
from multihop.wikidata import Cache

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'runs/cache/fireworks.sqlite'
SYSTEM = ('Answer with only the answer itself (a name, a place, or a year), with no explanation. '
          'If you are not sure, give your best guess.')
REMINDER = 'Answer with only the answer itself, with no explanation.'
JUDGE = dict(model='deepseek-v4p1-flash', temperature=0, max_tokens=4096)


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def ask(question, facts=()):
    """The prompt of every test: the facts, if any, then the question, then a reminder to answer only.

    Without the reminder right after the question, a model given many facts tends to reason in text
    and run out of tokens before it answers.
    """
    context = 'Facts:\n' + '\n'.join(facts) + '\n\n' if facts else ''
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': f'{context}Question: {question}\n{REMINDER}'}]


def grade(calls, golds, client):
    """Set `correct` and `method` (year, empty, exact or judge) on each call against its gold answer."""
    judged = []
    for call, gold in zip(calls, golds):
        if 'year' in gold:
            call.update(correct=year_of(call['response']) == gold['year'], method='year')
        elif not call['response'].strip():
            call.update(correct=False, method='empty')
        elif exact(call['response'], gold['forms']):
            call.update(correct=True, method='exact')
        else:
            judged.append((call, gold))
    params = {k: v for k, v in JUDGE.items() if k != 'model'}
    responses = client.map([(JUDGE['model'], judge_messages(c['question'], gold, c['response']), params)
                            for c, gold in judged])
    for (call, _), response in zip(judged, responses):
        call.update(correct=verdict(response['content']), method='judge')


def slug(model):
    return re.sub(r'[^\w.-]', '_', model)


def known_facts(calls):
    return {c['edge']: c['correct'] for c in calls}


def usable_chains(run, model):
    """The run's chains whose every fact the model knows, by its probe."""
    known = known_facts(read_jsonl(run / 'probes' / slug(model) / 'calls.jsonl'))
    return [c for c in read_jsonl(run / 'chains.jsonl') if all(known[h] for h in hops(c['entities'], c['relations']))]


def summarize(calls, edges, chains):
    known = known_facts(calls)
    by_relation = defaultdict(list)
    for e in edges.values():
        by_relation[e['relation']].append(known[e['id']])
    by_k = defaultdict(list)
    for c in chains:
        by_k[c['k']].append([known[h] for h in hops(c['entities'], c['relations'])])
    by_k = {k: dict(n=len(rows), all_known=mean(map(all, rows)),
                    independent=round(mean(h for row in rows for h in row) ** k, 4))
            for k, rows in sorted(by_k.items())}
    return dict(calls=len(calls), latent_violations=sum(not c['latent'] for c in calls),
                judged=sum(c['method'] == 'judge' for c in calls), known=mean(known.values()),
                by_relation={p: dict(edges=len(v), known=mean(v)) for p, v in sorted(by_relation.items())}, by_k=by_k)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--threads', type=int, default=32)
    args = parser.parse_args(argv)
    edges = {e['id']: e for e in read_jsonl(args.run / 'edges.jsonl')}
    chains = read_jsonl(args.run / 'chains.jsonl')
    client = Client(Cache(CACHE), threads=args.threads)
    for model in args.models:
        out = args.run / 'probes' / slug(model)
        out.mkdir(parents=True, exist_ok=False)
        asked = [(e, composed([e['relation']], e['subject'])) for e in edges.values()]
        responses = client.map([(model, ask(q), IMPLICIT) for _, q in asked])
        calls = [dict(edge=e['id'], question=q, response=r['content'], latent=latent(r))
                 for (e, q), r in zip(asked, responses)]
        grade(calls, [edges[c['edge']]['answer'] for c in calls], client)
        with open(out / 'calls.jsonl', 'w') as f:
            f.writelines(json.dumps(c) + '\n' for c in calls)
        summary = summarize(calls, edges, chains)
        write_json(out / 'summary.json', dict(model=model, params=IMPLICIT, prompt=ask('{question}'), judge=JUDGE, **summary))
        print(model, 'known', summary['known'], '| all hops known by k',
              {k: v['all_known'] for k, v in summary['by_k'].items()}, '| q^k',
              {k: v['independent'] for k, v in summary['by_k'].items()}, flush=True)


if __name__ == '__main__':
    main()
