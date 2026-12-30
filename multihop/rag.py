"""Retrieval-augmented answers over the invented facts of a fine-tuning run; python -m multihop.rag FT.

The knowledge base holds one passage per fact about an invented entity in FT, chain facts and fillers
alike, worded as in every prompt ("The spouse of X is Y."). A dense retriever (BGE by default)
embeds the passages; a query is embedded with the retriever's instruction and passages are ranked by
cosine similarity. Every chain of `groups` whose facts are all in the base is asked its composed
question by FT's base model, or with --tuned by the fine-tuned one, with reasoning off and the
prompt of every test, in four conditions:
- closed-book: no passages;
- rag: the `passages` passages most similar to the question, best first, as a RAG system retrieves;
- iterative: as many rounds, each taking the best passage not yet taken for the question and the
  passage the round before took (multi-hop dense retrieval); only the retriever follows the chain,
  so the model still answers in one pass;
- oracle: the rag passages with every missing fact of the chain in place of the lowest ranked others,
  in the retriever's order, which separates finding the facts from composing them.
Each hop of a chain is also asked alone with the passages retrieved for its own question (`rag` with
a hop), as a one-hop RAG system would answer it; a chain is usable when every hop is answered.
Each composed call records which hops its passages hold (`found`).

Writes FT/rag/{base,tuned}/calls.jsonl, contexts.jsonl and summary.json.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from multihop.abstract import show
from multihop.fireworks import IMPLICIT, Client, latent
from multihop.probe import CACHE, ask, grade, mean, read_jsonl
from multihop.record import write_json
from multihop.relations import RELATIONS, composed
from multihop.wikidata import Cache

BGE = 'Represent this sentence for searching relevant passages: '
CONDITIONS = ('closed-book', 'rag', 'iterative', 'oracle')


def knowledge(told, fillers, invented):
    """(passages, questions, golds, hops): one passage per fact about an invented entity, its one-hop
    question and gold, and for every chain the passage of each hop, None for a hop not in the base."""
    index, passages, questions, golds = {}, [], [], []

    def add(pid, subject, value, gold):
        text = f"The {RELATIONS[pid]['noun']} of {subject} is {show(value)}."
        if text not in index:
            index[text] = len(passages)
            passages.append(text)
            questions.append(composed([pid], subject))
            golds.append(gold)
        return index[text]

    hops = {t['id']: [add(p, t['names'][i], t['names'][i + 1], t['golds'][i]) if t['names'][i] in invented else None
                      for i, p in enumerate(t['relations'])] for t in told}
    for f in fillers:
        add(f['relations'][0], *f['names'], f['golds'][0])
    return passages, questions, golds, hops


def top(scores, n, taken=()):
    """The indices of the n highest scores, best first, skipping `taken`."""
    scores = scores.copy()
    scores[list(taken)] = -np.inf
    return [int(i) for i in np.argsort(-scores, kind='stable')[:n]]


def iterative(questions, passages, embed, docs, n):
    """n passages per question, one a round: the best not yet taken for the question and the last one taken."""
    taken, queries = [[] for _ in questions], list(questions)
    for _ in range(n):
        for chosen, scores in zip(taken, embed(queries) @ docs.T):
            chosen.append(top(scores, 1, chosen)[0])
        queries = [f'{q} {passages[chosen[-1]]}' for q, chosen in zip(questions, taken)]
    return taken


def oracle(ranked, scores, gold, n):
    """`ranked` with every gold passage in, the lowest ranked others out, in the retriever's order."""
    others = [d for d in ranked if d not in gold][:n - len(gold)]
    return sorted(others + list(gold), key=lambda d: -scores[d])


def summarize(calls, one_hop_ranks, n):
    """Retriever recall on one-hop questions; accuracy by condition and length, over all chains, usable
    ones (every hop answered alone) and those whose passages hold every hop; recall of each hop."""
    usable = defaultdict(lambda: True)
    for c in calls:
        if c['hop'] is not None:
            usable[c['chain']] &= c['correct']
    asked = [c for c in calls if c['hop'] is None]
    for c in asked:
        c['usable'] = usable[c['chain']]
    by_condition, hop_recall = defaultdict(dict), defaultdict(dict)
    for cd in CONDITIONS:
        for k in sorted({c['k'] for c in asked}):
            xs = [c for c in asked if c['condition'] == cd and c['k'] == k]
            found = [c for c in xs if all(c['found'])]
            by_condition[cd][k] = dict(n=len(xs), accuracy=mean(c['correct'] for c in xs),
                                       usable=mean(c['correct'] for c in xs if c['usable']),
                                       n_usable=sum(c['usable'] for c in xs), all_found=mean(all(c['found']) for c in xs),
                                       when_found=mean(c['correct'] for c in found))
            if cd != 'closed-book':
                hop_recall[cd][k] = [mean(c['found'][i] for c in xs) for i in range(k)]
    hops = [c for c in calls if c['hop'] is not None]
    return dict(one_hop_recall_at_1=mean(r == 0 for r in one_hop_ranks),
                one_hop_recall_at_n=mean(r < n for r in one_hop_ranks),
                one_hop_accuracy=mean(c['correct'] for c in hops),
                usable=mean(usable[ch] for ch in {c['chain'] for c in asked}),
                latent_violations=sum(not c['latent'] for c in calls),
                by_condition=by_condition, hop_recall=hop_recall)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ft', type=Path)
    parser.add_argument('--tuned', action='store_true', help="answer with FT's fine-tuned model")
    parser.add_argument('--groups', nargs='+', help='ask only the chains of these groups')
    parser.add_argument('--retriever', default='BAAI/bge-base-en-v1.5')
    parser.add_argument('--instruction', default=BGE, help="prefix of every query, as the retriever expects")
    parser.add_argument('--passages', type=int, default=10)
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args(argv)
    config = json.loads((args.ft / 'config.json').read_text())
    model = f"{config['model']}+{(args.ft / 'adapter').resolve()}" if args.tuned else config['model']
    out = args.ft / 'rag' / ('tuned' if args.tuned else 'base')
    out.mkdir(parents=True, exist_ok=False)
    invented = {name for pool in json.loads((args.ft / 'names.json').read_text()).values() for name, _ in pool}
    told = read_jsonl(args.ft / 'chains.jsonl')
    passages, questions, golds, hops = knowledge(told, read_jsonl(args.ft / 'fillers.jsonl'), invented)
    asked = [t for t in told if None not in hops[t['id']] and (not args.groups or t['group'] in args.groups)]
    n = args.passages

    import gc
    import torch
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(args.retriever, device='cuda')

    def embed(texts, query=True):
        return encoder.encode([args.instruction + t if query else t for t in texts], batch_size=128,
                              normalize_embeddings=True)

    docs = embed(passages, query=False)
    one_hop = embed(questions) @ docs.T
    one_hop_ranks = [int((s > s[i]).sum()) for i, s in enumerate(one_hop)]
    contexts = {}
    for t, scores in zip(asked, embed([t['question'] for t in asked]) @ docs.T):
        ranked = top(scores, n)
        contexts[t['id'], 'closed-book'] = []
        contexts[t['id'], 'rag'] = ranked
        contexts[t['id'], 'oracle'] = oracle(ranked, scores, hops[t['id']], n)
    for t, taken in zip(asked, iterative([t['question'] for t in asked], passages, embed, docs, n)):
        contexts[t['id'], 'iterative'] = taken
    del encoder
    gc.collect()
    torch.cuda.empty_cache()

    calls, golden, prompts = [], [], []
    for t in asked:
        for cd in CONDITIONS:
            context = contexts[t['id'], cd]
            calls.append(dict(chain=t['id'], k=t['k'], group=t['group'], condition=cd, hop=None, question=t['question'],
                              found=[h in context for h in hops[t['id']]]))
            golden.append(t['answer'])
            prompts.append(context)
        for i, h in enumerate(hops[t['id']]):
            calls.append(dict(chain=t['id'], k=t['k'], group=t['group'], condition='rag', hop=i, question=questions[h],
                              found=[one_hop_ranks[h] < n]))
            golden.append(golds[h])
            prompts.append(top(one_hop[h], n))
    client = Client(Cache(CACHE), threads=args.threads)
    responses = client.map([(model, ask(c['question'], [passages[d] for d in p]), IMPLICIT)
                            for c, p in zip(calls, prompts)])
    for c, r in zip(calls, responses):
        c.update(response=r['content'], latent=latent(r))
    grade(calls, golden, client)
    summary = summarize(calls, one_hop_ranks, n)
    with open(out / 'calls.jsonl', 'w') as f:
        f.writelines(json.dumps(c) + '\n' for c in calls)
    with open(out / 'contexts.jsonl', 'w') as f:
        f.writelines(json.dumps(dict(chain=c['chain'], condition=c['condition'], hop=c['hop'],
                                     passages=[passages[d] for d in p])) + '\n' for c, p in zip(calls, prompts))
    write_json(out / 'summary.json', dict(vars(args), ft=str(args.ft), model=model, knowledge_base=len(passages),
                                          chains=len(asked), prompt=ask('{question}', ['{passages}']), **summary))
    print(json.dumps({k: v for k, v in summary.items() if k != 'hop_recall'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
