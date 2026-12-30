"""Implicit vs. explicit composition; python -m multihop.explicit RUN FT [--conditions C ...] [--k 6].

Every condition reasks the composed questions of an implicit test, with the same prompt and facts,
with reasoning on, so the two differ only in whether the model may think in text before it answers.
A condition asks the chains its implicit test counted, and pairs each answer with the implicit one:
- memory: RUN's real chains the model knows, from RUN/evaluations/MODEL;
- decoys-N: the chain's facts among N look-alike chains (syllable names), read chains, from
  RUN/abstract-syllables/MODEL/decoys-N;
- names-N: the same with realistic invented names, as the paper's in-context test, from
  RUN/abstract-names-v2/MODEL/decoys-N;
- whole: every fact of FT in one prompt, read chains, from FT/longcontext/MODEL;
- weights: FT's fine-tuned model with no facts, usable chains of the weights group, from FT/tests;
- prompt: FT's base model with the facts among 4 look-alike chains, read chains, from FT/tests;
- weights-hops: each hop of the weights chains asked alone, as the tuned model's probe asked it, to
  tell recalling a fine-tuned fact while reasoning from following the chain.
The first three ask MODEL on Fireworks, the rest FT's local model. Each response records which
of the chain's bridge entities its reasoning names, a lower bound on the hops it followed in text.

Writes OUT/calls.jsonl and summary.json (OUT defaults to RUN/explicit).
"""
import argparse
import json
from pathlib import Path

from multihop.fireworks import Client
from multihop.grading import forms, normalize
from multihop.local import Local
from multihop.longcontext import plan
from multihop.probe import CACHE, ask, grade, mean, read_jsonl, slug, usable_chains
from multihop.record import write_json
from multihop.wikidata import Cache


def memory(run, ft, model):
    implicit = {c['chain']: c['correct'] for c in read_jsonl(run / 'evaluations' / slug(model) / 'calls.jsonl')}
    entities = {e['id']: e for e in read_jsonl(run / 'entities.jsonl')}
    return [dict(chain=c['id'], k=c['k'], model=model, implicit=implicit[c['id']], question=c['question'],
                 messages=ask(c['question']),
                 gold=c['answer'], bridges=[forms(entities[e]) for e in c['entities'][1:-1]])
            for c in usable_chains(run, model)]


def decoys(n, source='abstract-syllables'):
    def condition(run, ft, model):
        out = run / source / slug(model) / f'decoys-{n}'
        implicit = {c['chain']: c['correct'] for c in read_jsonl(out / 'calls.jsonl') if c['hop'] is None and c['read']}
        return [dict(chain=t['id'], k=t['k'], model=model, implicit=implicit[t['id']],
                     question=t['question'], messages=ask(t['question'], t['facts']), gold=t['answer'],
                     bridges=[[normalize(name)] for name in t['names'][1:-1]])
                for t in read_jsonl(out / 'chains.jsonl') if t['id'] in implicit]
    return condition


def whole(run, ft, model):
    implicit = {c['chain']: c['correct'] for c in read_jsonl(ft / 'longcontext' / slug(model) / 'calls.jsonl')
                if c['condition'] == 'full' and c['hop'] is None and c['read']}
    names = {t['id']: t['names'] for t in read_jsonl(ft / 'chains.jsonl')}
    calls, golden, contexts = plan(ft, seed=0)
    return [dict(chain=c['chain'], k=c['k'], model=model, implicit=implicit[c['chain']], session=True,
                 question=c['question'], messages=ask(c['question'], context), gold=g,
                 bridges=[[normalize(n)] for n in names[c['chain']][1:-1]])
            for c, g, context in zip(calls, golden, contexts)
            if c['condition'] == 'full' and c['hop'] is None and c['chain'] in implicit]


def tests(name, tuned):
    def condition(run, ft, model):
        config = json.loads((ft / 'config.json').read_text())
        model = f"{config['model']}+{(ft / 'adapter').resolve()}" if tuned else config['model']
        implicit = {c['chain']: c['correct'] for c in read_jsonl(ft / 'tests' / 'calls.jsonl')
                    if c.get('condition') == name and c['hop'] is None and c['usable'] and c['read']}
        facts = {p['chain']: p['facts'] for p in read_jsonl(ft / 'tests' / 'prompts.jsonl') if p['condition'] == name}
        return [dict(chain=t['id'], k=t['k'], model=model, implicit=implicit[t['id']],
                     question=t['question'], messages=ask(t['question'], facts.get(t['id'], ())), gold=t['answer'],
                     bridges=[[normalize(str(n))] for n in t['names'][1:-1]])
                for t in read_jsonl(ft / 'chains.jsonl') if t['id'] in implicit]
    return condition


def weights_hops(run, ft, model):
    """Each hop of the weights chains alone, as the tuned model's probe asked it with reasoning off."""
    config = json.loads((ft / 'config.json').read_text())
    model = f"{config['model']}+{(ft / 'adapter').resolve()}"
    calls = read_jsonl(ft / 'tests' / 'calls.jsonl')
    asked = {c['chain'] for c in calls if c.get('condition') == 'weights' and c['hop'] is None and c['usable'] and c['read']}
    probes = {(c['chain'], c['hop']): c for c in calls if c['condition'] == 'probe' and c['model'] == 'tuned'}
    out = []
    for t in read_jsonl(ft / 'chains.jsonl'):
        for i, g in enumerate(t['golds'] if t['id'] in asked else []):
            p = probes[t['id'], i]
            out.append(dict(chain=t['id'], k=t['k'], hop=i, model=model, implicit=p['correct'], question=p['question'],
                            messages=ask(p['question']), gold=g, bridges=[]))
    return out


CONDITIONS = dict(memory=memory, **{f'decoys-{n}': decoys(n) for n in (2, 4, 8, 16, 32, 64, 128)},
                  **{f'names-{n}': decoys(n, 'abstract-names-v2') for n in (16,)},
                  whole=whole, weights=tests('weights', tuned=True), prompt=tests('prompt', tuned=False),
                  **{'weights-hops': weights_hops})


def named(reasoning, bridges):
    """For each bridge, whether the reasoning names it by any of its forms."""
    text = f' {normalize(reasoning)} '
    return [any(f' {f} ' in text for f in fs) for fs in bridges]


def summarize(calls):
    out = {}
    for cd in dict.fromkeys(c['condition'] for c in calls):
        xs = [c for c in calls if c['condition'] == cd]
        out[cd] = dict(n=len(xs), implicit=sum(c['implicit'] for c in xs), explicit=sum(c['correct'] for c in xs),
                       truncated=sum(c['finish'] == 'length' for c in xs),
                       no_reasoning=sum(not c['reasoning'] for c in xs),
                       all_bridges_named=mean(all(c['named']) for c in xs),
                       correct_when_all_named=mean(c['correct'] for c in xs if all(c['named'])),
                       completion_tokens=mean(c['completion_tokens'] or 0 for c in xs),
                       prompt_tokens=sum(c.get('prompt_tokens') or 0 for c in xs),
                       cached_tokens=sum(c.get('cached_tokens') or 0 for c in xs))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('ft', type=Path)
    parser.add_argument('--conditions', nargs='+', default=['memory', 'decoys-2', 'decoys-16', 'decoys-128', 'whole'],
                        choices=CONDITIONS)
    parser.add_argument('--model', default='deepseek-v4p1-flash-1017')
    parser.add_argument('--k', type=int, nargs='+', default=[6])
    parser.add_argument('--limit', type=int, help='ask only the first chains of each condition and k (a pilot)')
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--batch', type=int, default=8, help='local batch; long reasoning needs a small one')
    parser.add_argument('--session', default='multihop-longcontext', help="`whole`'s cache session, as longcontext's")
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.run / 'explicit'
    params = dict(temperature=0, max_tokens=args.max_tokens)  # reasoning on: the model's default
    calls = []
    for cd in args.conditions:
        xs = [dict(condition=cd, **c) for c in CONDITIONS[cd](args.run, args.ft, args.model)]
        calls += [c for k in args.k for c in [c for c in xs if c['k'] == k][:args.limit]]
    cache = Cache(CACHE)
    client = Client(cache, threads=args.threads)
    client.local = Local(cache, batch=args.batch)
    jobs = [(c['model'], c['messages'], dict(params, user=args.session) if c.get('session') else params) for c in calls]
    if (first := next((j for j, c in zip(jobs, calls) if c.get('session')), None)):
        client.chat(first[0], first[1], **first[2])  # warms the prompt cache before the rest go in parallel
    responses = client.map(jobs)
    for c, r in zip(calls, responses):
        c.update(response=r['content'], reasoning=r['reasoning'], named=named(r['reasoning'], c['bridges']),
                 completion_tokens=r['completion_tokens'], reasoning_tokens=r['reasoning_tokens'],
                 finish=r['finish'], prompt_tokens=r.get('prompt_tokens'), cached_tokens=r.get('cached_tokens'))
    grade(calls, [c['gold'] for c in calls], client)
    summary = summarize(calls)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'calls.jsonl', 'w') as f:
        f.writelines(json.dumps({k: v for k, v in c.items() if k not in ('messages', 'bridges', 'gold')}) + '\n' for c in calls)
    write_json(out / 'summary.json', dict(vars(args), run=str(args.run), ft=str(args.ft), out=str(out),
                                          params=params, prompt=ask('{question}', ['{facts}']), by_condition=summary))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
