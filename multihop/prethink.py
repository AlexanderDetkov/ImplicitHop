"""Think about the material first, then answer in one pass; python -m multihop.prethink RUN [--k K ...].

No system prompt and no hint of the question. The first user turn gives the material and asks the model
only to think about it deeply: the chain's facts among N look-alike chains (names-N, read chains of
RUN/abstract-names-v2/MODEL/decoys-N), or the chain's start (memory, RUN's real chains the model knows).
The model thinks as long as it wants. The next user turn asks the composed question, and the model's turn
is prefilled through the model's raw template so that it answers at once (DeepSeek V4: '</think>Answer:',
as in scripts/trace_cut.py; Kimi K3: '<|open|>response<|sep|>Answer:'). Each chain is asked three ways:
- fresh: one turn, the facts (if any) and the question, no thinking at all;
- dropped: two turns, the model's reply to the first kept and its thinking dropped, as chat templates do;
- kept: two turns, its thinking kept in place, as Kimi K3's own template keeps it.
Each record also says whether the first turn names the gold answer and which bridges it names.
Writes OUT/calls.jsonl and summary.json (OUT defaults to RUN/prethink/MODEL).
"""
import argparse
import json
from pathlib import Path

from multihop.explicit import named
from multihop.fireworks import Client
from multihop.grading import forms, normalize
from multihop.probe import CACHE, grade, read_jsonl, slug, usable_chains
from multihop.record import write_json
from multihop.wikidata import Cache

class DeepSeek:
    bos, think, answer = '<｜begin▁of▁sentence｜>', '<｜Assistant｜><think>', '<｜Assistant｜></think>Answer:'
    user = staticmethod(lambda text: f'<｜User｜>{text}')
    kept = staticmethod(lambda trace, reply: f'<｜Assistant｜><think>{trace}</think>{reply}<｜end▁of▁sentence｜>')
    dropped = staticmethod(lambda reply: f'<｜Assistant｜></think>{reply}<｜end▁of▁sentence｜>')

    @staticmethod
    def split(text):
        """The thinking and the reply of a generated turn (no reply if cut off while thinking)."""
        trace, _, reply = text.partition('</think>')
        return trace, reply

    @staticmethod
    def clean(text):
        return text.strip()


class Kimi:
    """Kimi K3's template, as Fireworks renders it (raw_output); its prior thinking stays in the history."""
    A, END = '<|open|>message role="assistant"<|sep|>', '<|close|>message<|sep|><|end_of_msg|>'
    bos, think, answer = '', A + '<|open|>think<|sep|>', A + '<|open|>response<|sep|>Answer:'
    user = staticmethod(lambda text: f'<|open|>message role="user"<|sep|>{text}{Kimi.END}')
    kept = staticmethod(lambda trace, reply: f'{Kimi.A}<|open|>think<|sep|>{trace}<|close|>think<|sep|>'
                                             f'<|open|>response<|sep|>{reply}<|close|>response<|sep|>{Kimi.END}')
    dropped = staticmethod(lambda reply: f'{Kimi.A}<|open|>response<|sep|>{reply}<|close|>response<|sep|>{Kimi.END}')

    @staticmethod
    def split(text):
        trace, _, rest = text.partition('<|close|>think<|sep|>')
        return trace, rest.removeprefix('<|open|>response<|sep|>').partition('<|close|>response')[0]

    @staticmethod
    def clean(text):
        return text.partition('<|close|>')[0].strip()


TEMPLATES = {'deepseek-v4': DeepSeek, 'kimi-k3': Kimi}


def template(model):
    return next(t for prefix, t in TEMPLATES.items() if model.startswith(prefix))


ASK = 'Question: {question}\nGive your answer as: Answer: <answer>'
THINK = dict(temperature=0.6, top_p=0.95)  # DeepSeek's sampling for thinking; greedy loops on long traces
ANSWER = dict(temperature=0, max_tokens=48)
WAYS = ('fresh', 'dropped', 'kept')


def names(n):
    def condition(run, model):
        out = run / 'abstract-names-v2' / slug(model) / f'decoys-{n}'
        read = {c['chain'] for c in read_jsonl(out / 'calls.jsonl') if c['hop'] is None and c['read']}
        return [dict(chain=t['id'], k=t['k'], question=t['question'], gold=t['answer'],
                     facts='Facts:\n' + '\n'.join(t['facts']) + '\n\n',
                     setup='Facts:\n' + '\n'.join(t['facts']) + '\n\nThink deeply about these facts.',
                     bridges=[[normalize(str(x))] for x in t['names'][1:-1]])
                for t in read_jsonl(out / 'chains.jsonl') if t['id'] in read]
    return condition


def memory(run, model):
    entities = {e['id']: e for e in read_jsonl(run / 'entities.jsonl')}
    return [dict(chain=c['id'], k=c['k'], question=c['question'], gold=c['answer'], facts='',
                 setup=f"Think deeply about {c['start']['name']}.",
                 bridges=[forms(entities[e]) for e in c['entities'][1:-1]])
            for c in usable_chains(run, model)]


CONDITIONS = dict(memory=memory, **{f'names-{n}': names(n) for n in (16,)})


def prompt(t, c, way, trace='', reply=''):
    ask = ASK.format(question=c['question'])
    if way == 'fresh':
        return t.bos + t.user(c['facts'] + ask) + t.answer
    turn = t.kept(trace, reply) if way == 'kept' else t.dropped(reply)
    return t.bos + t.user(c['setup']) + turn + t.user(ask) + t.answer


def answer_in(text, gold):
    text = f' {normalize(text)} '
    return f" {gold['year']} " in text if 'year' in gold else any(f' {f} ' in text for f in gold['forms'])


def summarize(calls):
    out = {}
    for cd in dict.fromkeys(c['condition'] for c in calls):
        for k in sorted({c['k'] for c in calls if c['condition'] == cd}):
            xs = [c for c in calls if c['condition'] == cd and c['k'] == k]
            hit = [c for c in xs if c['answer_in_trace']]
            out[f'{cd} k={k}'] = dict(
                n=len(xs), **{w: sum(c['correct'][w] for c in xs) for w in WAYS},
                setup_tokens=round(sum(c['setup_tokens'] for c in xs) / len(xs)),
                setup_truncated=sum(c['setup_finish'] == 'length' for c in xs),
                answer_in_trace=len(hit), kept_when_in_trace=sum(c['correct']['kept'] for c in hit),
                kept_when_not=sum(c['correct']['kept'] for c in xs if not c['answer_in_trace']),
                all_bridges_named=sum(all(c['named']) for c in xs))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--conditions', nargs='+', default=['names-16', 'memory'], choices=CONDITIONS)
    parser.add_argument('--model', default='deepseek-v4p1-flash-1017', help='a DeepSeek V4 or Kimi K3 model (their raw templates)')
    parser.add_argument('--k', type=int, nargs='+', default=[2, 3, 4, 5, 6])
    parser.add_argument('--limit', type=int, help='ask only the first chains of each condition and k')
    parser.add_argument('--max-tokens', type=int, default=32768, help="the first turn's limit")
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.run / 'prethink' / slug(args.model)
    think, t = dict(THINK, max_tokens=args.max_tokens), template(args.model)
    calls = []
    for cd in args.conditions:
        xs = [dict(condition=cd, **c) for c in CONDITIONS[cd](args.run, args.model)]
        calls += [c for k in args.k for c in [c for c in xs if c['k'] == k][:args.limit]]
    client = Client(Cache(CACHE), threads=args.threads)
    setups = client.map([(args.model, None, dict(think, prompt=t.bos + t.user(c['setup']) + t.think))
                         for c in calls])
    for c, s in zip(calls, setups):
        trace, reply = t.split(s['content'])
        text = trace + '\n' + reply
        c.update(trace=trace, reply=reply, setup_finish=s['finish'], setup_tokens=s['completion_tokens'],
                 answer_in_trace=answer_in(text, c['gold']), named=named(text, c['bridges']))
    jobs = [(args.model, None, dict(ANSWER, prompt=prompt(t, c, w, c['trace'], c['reply']))) for c in calls for w in WAYS]
    answers = iter(client.map(jobs))
    asked = [dict(question=c['question'], response=t.clean(next(answers)['content'])) for c in calls for _ in WAYS]
    grade(asked, [c['gold'] for c in calls for _ in WAYS], client)
    for i, c in enumerate(calls):
        c['response'] = {w: asked[3 * i + j]['response'] for j, w in enumerate(WAYS)}
        c['correct'] = {w: asked[3 * i + j]['correct'] for j, w in enumerate(WAYS)}
    summary = summarize(calls)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'calls.jsonl', 'w') as f:
        f.writelines(json.dumps({k: v for k, v in c.items() if k not in ('facts', 'bridges')}) + '\n' for c in calls)
    write_json(out / 'summary.json', dict(vars(args), run=str(args.run), out=str(out), think=think, answer=ANSWER,
                                          prompts={w: prompt(t, dict(facts='{facts}', setup='{setup}', question='{question}'),
                                                             w, '{trace}', '{reply}') for w in WAYS},
                                          by_condition=summary))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
