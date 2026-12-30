"""Every invented fact of a fine-tuning run in one prompt; python -m multihop.longcontext FT [--model M].

The prompt holds the knowledge base of `rag` (one passage per fact about an invented entity, chain
facts and fillers: 4,136 passages, about 47k tokens, for the main run) in one fixed random order, so
every request shares one long prefix and only the question at the end differs. Every chain whose
facts are all in the base is asked its composed question (`full`) and each of its hops alone; a
chain counts when every hop is answered (`read`), as in `tuned`. `oracle` asks the composed question
over the 10 passages of `rag`'s oracle (the chain's facts and the passages retrieved around them)
when FT/rag/base/contexts.jsonl exists, as the short-context comparison. Reasoning is off and the
prompt is that of every test.

Fireworks caches prompt prefixes on each replica and bills cached tokens at a fraction of the input
price, so requests carry a session id (`user`) that keeps them on one replica, and one request warms
the cache before the rest go in parallel. Each response records its prompt and cached tokens.

Writes FT/longcontext/<model>/calls.jsonl and summary.json.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, ask, grade, mean, read_jsonl, slug
from multihop.rag import knowledge
from multihop.record import write_json
from multihop.wikidata import Cache


def plan(ft, seed):
    """(calls, golds, contexts): the full-context questions first, then the oracle ones."""
    invented = {name for pool in json.loads((ft / 'names.json').read_text()).values() for name, _ in pool}
    told = read_jsonl(ft / 'chains.jsonl')
    passages, questions, golds, hops = knowledge(told, read_jsonl(ft / 'fillers.jsonl'), invented)
    told = [t for t in told if None not in hops[t['id']]]
    everything = random.Random(seed).sample(passages, len(passages))
    calls, golden, contexts = [], [], []
    for t in told:
        asked = [(None, t['question'], t['answer'])] + [(i, questions[h], golds[h]) for i, h in enumerate(hops[t['id']])]
        for hop, question, gold in asked:
            calls.append(dict(chain=t['id'], k=t['k'], group=t['group'], condition='full', hop=hop, question=question))
            golden.append(gold)
            contexts.append(everything)
    rag = ft / 'rag' / 'base' / 'contexts.jsonl'
    if rag.exists():
        oracle = {c['chain']: c['passages'] for c in read_jsonl(rag) if c['condition'] == 'oracle' and c['hop'] is None}
        for t in told:
            calls.append(dict(chain=t['id'], k=t['k'], group=t['group'], condition='oracle', hop=None,
                              question=t['question']))
            golden.append(t['answer'])
            contexts.append(oracle[t['id']])
    return calls, golden, contexts


def summarize(calls):
    """Accuracy by condition and length over all chains and over those whose every hop is read; tokens."""
    read = defaultdict(lambda: True)
    for c in calls:
        if c['hop'] is not None:
            read[c['chain']] &= c['correct']
    asked = [c for c in calls if c['hop'] is None]
    for c in asked:
        c['read'] = read[c['chain']]
    by_condition = defaultdict(dict)
    for cd in sorted({c['condition'] for c in asked}):
        for k in sorted({c['k'] for c in asked}):
            xs = [c for c in asked if c['condition'] == cd and c['k'] == k]
            by_condition[cd][k] = dict(n=len(xs), accuracy=mean(c['correct'] for c in xs),
                                       n_read=sum(c['read'] for c in xs),
                                       read_accuracy=mean(c['correct'] for c in xs if c['read']))
    return dict(hop_accuracy=mean(c['correct'] for c in calls if c['hop'] is not None),
                read=mean(read[ch] for ch in {c['chain'] for c in asked}),
                latent_violations=sum(not c['latent'] for c in calls),
                prompt_tokens=sum(c.get('prompt_tokens') or 0 for c in calls),
                cached_tokens=sum(c.get('cached_tokens') or 0 for c in calls), by_condition=by_condition)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ft', type=Path)
    parser.add_argument('--model', default='deepseek-v4p1-flash-1017')
    parser.add_argument('--seed', type=int, default=0, help='the order of the facts')
    parser.add_argument('--session', default='multihop-longcontext', help='session id that keeps requests on one replica')
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args(argv)
    out = args.ft / 'longcontext' / slug(args.model)
    out.mkdir(parents=True, exist_ok=False)
    calls, golden, contexts = plan(args.ft, args.seed)
    params = dict(IMPLICIT, user=args.session)
    jobs = [(args.model, ask(c['question'], context), params) for c, context in zip(calls, contexts)]
    client = Client(Cache(CACHE), threads=args.threads)
    responses = [client.chat(jobs[0][0], jobs[0][1], **params)] + client.map(jobs[1:])  # the first warms the cache
    for c, r in zip(calls, responses):
        c.update(response=r['content'], latent=latent(r), prompt_tokens=r.get('prompt_tokens'),
                 cached_tokens=r.get('cached_tokens'))
    grade(calls, golden, client)
    summary = summarize(calls)
    with open(out / 'calls.jsonl', 'w') as f:
        f.writelines(json.dumps(c) + '\n' for c in calls)
    write_json(out / 'summary.json', dict(vars(args), ft=str(args.ft), params=params, passages=len(contexts[0]),
                                          prompt=ask('{question}', ['{facts}']), **summary))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
