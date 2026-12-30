"""Facts taught by fine-tuning; python -m multihop.finetune RUN OUT --model hf4:REPO [options].

RUN's chains of each length in `hops` are split into four groups of `per_group` chains, and every
chain is retold with invented names (see `names`, here from `--names`) that are unique over the
whole training set, so no two entities share a name. Only some hops of a chain are trained:
- weights: every hop, so the chain is in the weights alone;
- weights-prompt: the first m = k // 2 hops (the rest will be given in the prompt);
- prompt-weights: the last k - m hops (the first m will be given in the prompt);
- weights-memory: only the first hop, from an invented start to the chain's second entity (the
  bridge), which keeps its real name; the rest of the chain is real, and only chains whose remaining
  hops the base model knows, by its `probe` of RUN, are in this group;
- together (only if asked for, in `--groups`): every hop, as in weights, but told in passages;
- ordered (only if asked for): every hop, as in weights, but hop i of k only into the LoRA weights of
  the i-th of k equal bands of layers, so each fact is stored after the one before it. If a fact
  learned apart cannot be composed because the bridge is resolved too late in the forward pass to
  start the next lookup, storing the hops in order should help.
Each trained fact is one example per statement of its relation (`relations.STATEMENTS`), so no
example holds two facts, and no chain's fact is ever trained as a question. A together chain is
instead told in as many passages, the j-th stating every hop in order in its j-th statement: each
fact is seen as often, but always beside the rest of its chain, the condition under which separately
learned facts were found to compose (Balesni et al., the two-hop curse).

Facts learned only as statements are stored but not reliably retrieved by a question: a model that
completes "The spouse of Nathan Dalton is" with the right name answers "Who is the spouse of Nathan
Dalton?" with another trained name (with Qwen3-14B, 97% against 68% of facts). So `fillers` more
facts, outside every chain, are each made like a random trained fact (same relation and kinds of
name), and trained both as statements and as the one-hop question with the prompt of every test,
the loss on the answer alone: the model learns to answer questions from facts it was told, and is
then asked the chains' facts, whose questions it never saw. Composed questions are never trained.
Fillers alone lift question recall only to about half the trained facts (lr 1e-4), too few for long
chains to be usable, so `--questions` also trains every trained hop of the chains as its one-hop
question: the probe then checks recall of a trained question, and still no composed one is trained.

Training on invented facts alone also overwrites what the model knew: after it, Qwen3-14B answered
14% of real one-hop questions it had answered right. So `replay` real facts are trained as questions
too, each with the base model's own right answer: facts of `--replay-from`'s chains (another run)
that share no entity with RUN's chains, so none is a fact the tests ask or a step to one.

The model learns by LoRA on every linear layer, with the causal LM loss on each example's sentence
or answer; statements and questions are batched apart, so a statement is never padded to a
question's length. After each epoch a fixed sample of the chains' trained facts is asked as one-hop
questions (`known`), and so are `held` real facts of RUN the base model knows (`kept`, right or the
base model's answer); training stops once `known` reaches `target`, or after `epochs`.

Writes OUT/config.json, source/, names.json, chains.jsonl (each retold chain with its group, names,
trained hops and the gold answer of every hop), fillers.jsonl, train.jsonl, log.jsonl, probes-EPOCH.jsonl
(every probe's answer) and adapter/;
the tuned model is then MODEL+OUT/adapter (see `local`).
"""
import argparse
import json
from pathlib import Path
import random
import re
import time

from multihop import chains as chainlib
from multihop.abstract import gold, show
from multihop.grading import clean, exact, normalize, year_of
from multihop.local import generate, load
from multihop.names import YEARS, draw, kinds, sex
from multihop.probe import ask, mean, read_jsonl, slug
from multihop.record import create, environment, save_source, write_json
from multihop.relations import composed, statements

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('weights', 'weights-prompt', 'prompt-weights', 'weights-memory')


def trained(group, k):
    m = k // 2
    return dict(zip(GROUPS + ('together', 'ordered'),
                    (range(k), range(m), range(m, k), range(1), range(k), range(k))))[group]


def band(told, i):
    """The share of layers, [from, to), that hop i of an ordered chain is trained into; {} otherwise."""
    return dict(band=[i / told['k'], (i + 1) / told['k']]) if told.get('group') == 'ordered' else {}


def split(chains, known, per_group, rng, groups=GROUPS):
    """{group: chains}: per length, weights-memory first from the chains whose later hops are known."""
    out = {g: [] for g in groups}
    for k in sorted({c['k'] for c in chains}):
        cs = [c for c in chains if c['k'] == k]
        rng.shuffle(cs)
        memory = [c for c in cs if all(known[h] for h in chainlib.hops(c['entities'], c['relations'])[1:])
                  ][:per_group] if 'weights-memory' in groups else []
        rest = [c for c in cs if c not in memory]
        for i, g in enumerate(g for g in groups if g != 'weights-memory'):
            out[g] += rest[i * per_group:(i + 1) * per_group]
        if memory:
            out['weights-memory'] += memory
    return out


def retell(chain, group, kind, rng, pools, taken, records):
    """The chain with invented names, unique in `taken`; in weights-memory only its start is invented."""
    used, lookup = set(), records.get
    if group == 'weights-memory':
        names = [draw(kind[0], rng, used, pools, taken)] + [
            v if isinstance(v, int) else records[v]['enwiki'] for v in chain['entities'][1:]]
        golds = [chainlib.answer(v, lookup) for v in chain['entities'][1:]]
    else:
        names = [rng.choice(YEARS) if kd == 'year' else draw(kd, rng, used, pools, taken) for kd in kind]
        golds = [gold(v) for v in names[1:]]
    return dict(id=chain['id'], k=chain['k'], group=group, m=chain['k'] // 2, relations=chain['relations'],
                entities=chain['entities'], kinds=kind, names=names, trained=list(trained(group, chain['k'])),
                question=composed(chain['relations'], names[0]), golds=golds, answer=golds[-1])


def fillers(told, n, rng, pools, taken):
    """`n` facts outside every chain, each like a random trained fact: its relation and kinds of name."""
    patterns = [(t['relations'][i], t['kinds'][i:i + 2]) for t in told for i in t['trained']]
    out = []
    for j in range(n):
        pid, kind = rng.choice(patterns)
        used = set()
        names = [rng.choice(YEARS) if kd == 'year' else draw(kd, rng, used, pools, taken) for kd in kind]
        out.append(dict(id=f'filler-{j:04d}', relations=[pid], names=names, golds=[gold(names[1])]))
    return out


def replay(run, source, model, n, rng):
    """Up to `n` real facts of `source`'s chains that the base model answers right, as questions with
    its own answers; none shares an entity with `run`'s chains."""
    import gc
    from multihop.fireworks import IMPLICIT, Client
    from multihop.probe import CACHE, grade
    from multihop.wikidata import Cache
    tested = {e for c in read_jsonl(run / 'chains.jsonl') for e in c['entities'] if not isinstance(e, int)}
    edges = [e for e in read_jsonl(source / 'edges.jsonl')
             if e['id'].split('|')[0] not in tested and e['answer'].get('id') not in tested]
    edges = rng.sample(edges, min(2 * n, len(edges)))  # the base model knows about half
    client = Client(Cache(CACHE))
    calls = [dict(edge=e['id'], question=composed([e['relation']], e['subject'])) for e in edges]
    for c, r in zip(calls, client.map([(model, ask(c['question']), IMPLICIT) for c in calls])):
        c.update(response=r['content'])
    grade(calls, [e['answer'] for e in edges], client)
    client.local = None  # frees the GPU for training
    gc.collect()
    return [dict(chain=c['edge'], hop=0, question=c['question'], answer=c['response'])
            for c in calls if c['correct']][:n]


def examples(rows, tokenizer):
    """(prompt ids, target ids, layer band or None) of training rows: a statement is all target; a
    question is asked with the prompt of every test and its answer is the target, as the model would
    write it."""
    out = []
    for r in rows:
        if 'text' in r:
            out.append(([], tokenizer(r['text']).input_ids, r.get('band')))  # with Llama's <|begin_of_text|>
        else:
            asked = ask(r['question'])
            prompt = tokenizer.apply_chat_template(asked, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            full = tokenizer.apply_chat_template(asked + [dict(role='assistant', content=r['answer'])],
                                                 tokenize=False, enable_thinking=False)
            assert full.startswith(prompt)
            out.append((tokenizer(prompt, add_special_tokens=False).input_ids,
                        tokenizer(full[len(prompt):], add_special_tokens=False).input_ids, r.get('band')))
    return out


def batch(examples, pad):
    """Right-padded input ids, attention mask and labels, with the loss on targets only."""
    import torch
    width = max(len(p) + len(t) for p, t, *_ in examples)
    ids = [p + t + [pad] * (width - len(p) - len(t)) for p, t, *_ in examples]
    labels = [[-100] * len(p) + t + [-100] * (width - len(p) - len(t)) for p, t, *_ in examples]
    mask = [[1] * (len(p) + len(t)) + [0] * (width - len(p) - len(t)) for p, t, *_ in examples]
    return dict(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask), labels=torch.tensor(labels))


def batches(order, tokens, rng):
    """Batches of examples of one layer band and about the same length, each at most `tokens` once
    padded, in random order.

    Lengths differ fivefold (a statement is about 14 tokens, a question with its prompt 75, a passage
    up to 90), so a batch of a fixed number of examples would mostly be padding or not fit.
    """
    out, part = [], []
    within = lambda x: x[2] if len(x) > 2 and x[2] else []
    for x in sorted(order, key=lambda x: (within(x), len(x[0]) + len(x[1]), rng.random())):
        if part and ((len(x[0]) + len(x[1])) * (len(part) + 1) > tokens or within(x) != within(part[-1])):
            out.append(part)
            part = []
        part.append(x)
    out.append(part)
    rng.shuffle(out)
    return out


def loss_of(net, inputs):
    """Mean cross-entropy over target tokens, with logits only there: logits over a 152k vocabulary at
    every position of a batch of questions do not fit beside a 14B model in 24 GB."""
    import torch.nn.functional as F
    causal = net.get_base_model()
    hidden = causal.model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask']).last_hidden_state
    labels = inputs['labels'][:, 1:]
    keep = labels != -100
    return F.cross_entropy(causal.lm_head(hidden[:, :-1][keep]).float(), labels[keep])


def right(response, gold):
    return year_of(response) == gold['year'] if 'year' in gold else exact(response, gold['forms'])


def train(model, rows, probes, held, out, args):
    """LoRA on every linear layer; saves the adapter after every epoch and logs loss and probe accuracy."""
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    # The base stays in bf16, as loaded: peft's 4-bit preparation casts it to fp32, which sends 4-bit
    # layers down a dequantizing path that runs a 14B model out of 24 GB on its first batch.
    net, tokenizer = load(model)
    net = get_peft_model(net, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                         target_modules='all-linear', task_type='CAUSAL_LM'))
    weights = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup))
    rng, order = random.Random(args.seed), examples(rows, tokenizer)
    layers, depth = [], net.config.num_hidden_layers
    for name, p in net.named_parameters():
        if p.requires_grad:
            layers.append((p, int(re.search(r'\.layers\.(\d+)\.', name)[1])))
    print(f'{sum(p.numel() for p in weights):,} trained parameters, {len(order)} examples', flush=True)
    for epoch in range(1, args.epochs + 1):
        start, losses = time.time(), []
        net.train()
        for part in batches(order, args.tokens, rng):
            inputs = {k: v.to(net.device) for k, v in batch(part, tokenizer.pad_token_id).items()}
            loss = loss_of(net, inputs)
            loss.backward()
            if len(part[0]) > 2 and part[0][2]:  # an ordered hop: only its band of layers learns it
                low, high = (round(f * depth) for f in part[0][2])
                for p, layer in layers:
                    if not low <= layer < high:
                        p.grad = None
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        net.eval()
        responses = generate(net, tokenizer, [ask(q) for q, *_ in probes + held], 48)
        known, kept = responses[:len(probes)], responses[len(probes):]
        row = dict(epoch=epoch, loss=mean(losses), last_loss=mean(losses[-20:]), seconds=round(time.time() - start),
                   known=mean(right(r['content'], g) for r, (_, g) in zip(known, probes)),
                   kept=mean(right(r['content'], g) or normalize(clean(r['content'])) == normalize(clean(b))
                             for r, (_, g, b) in zip(kept, held)),
                   memory=torch.cuda.max_memory_allocated() // 2 ** 20)
        with open(out / 'log.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        with open(out / f'probes-{epoch:02d}.jsonl', 'w') as f:
            f.writelines(json.dumps(dict(question=q, response=r['content'], gold=g, base=b[0] if b else None)) + '\n'
                         for (q, g, *b), r in zip(probes + held, responses))
        print(row, flush=True)
        net.save_pretrained(out / 'adapter')
        if row['known'] >= args.target:
            break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', required=True, help='a local model, hf:REPO or hf4:REPO (see `local`)')
    parser.add_argument('--names', type=Path, required=True, help='name pools written by `names`')
    parser.add_argument('--hops', type=int, nargs='+', default=[2, 3, 4, 5, 6])
    parser.add_argument('--groups', nargs='+', default=list(GROUPS), choices=GROUPS + ('together', 'ordered'))
    parser.add_argument('--per-group', type=int, default=50, help='chains of each group per length')
    parser.add_argument('--fillers', type=int, default=1000, help='facts outside the chains, also trained as questions')
    parser.add_argument('--questions', action='store_true', help="also train each chain fact's one-hop question")
    parser.add_argument('--replay', type=int, default=1000,
                        help='real facts the base model knows, trained as questions')
    parser.add_argument('--replay-from', type=Path, help="a run whose chains' facts are replayed (not RUN)")
    parser.add_argument('--replay-rows', type=Path,
                        help="take the replayed facts from another run's train.jsonl instead of asking the base model")
    parser.add_argument('--held', type=int, default=300, help="RUN's real facts probed after every epoch")
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--alpha', type=float, default=64)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--tokens', type=int, default=600, help='padded tokens per batch (21 GB for Qwen3-14B)')
    parser.add_argument('--warmup', type=int, default=50, help='steps of linear warmup, then a constant rate')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--target', type=float, default=0.95, help='stop once this share of probed facts is known')
    parser.add_argument('--probes', type=int, default=400, help='trained facts probed after every epoch')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry', action='store_true', help='write the chains and sentences, but do not train')
    args = parser.parse_args(argv)
    out = create(args.output, ROOT / 'multihop')
    save_source(out, ROOT / 'multihop')
    write_json(out / 'config.json', dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                         output=str(out),
                                         environment=environment(('torch', 'transformers', 'peft', 'bitsandbytes'))))
    pools = json.loads(args.names.read_text())
    (out / 'names.json').write_text(json.dumps(pools))
    records = {e['id']: e for e in read_jsonl(args.run / 'entities.jsonl')}
    known = {c['edge']: c['correct'] for c in read_jsonl(args.run / 'probes' / slug(args.model) / 'calls.jsonl')}
    chains = [c for c in read_jsonl(args.run / 'chains.jsonl') if c['k'] in args.hops]
    rng, taken = random.Random(args.seed), set()
    told = [retell(c, g, kinds(c['relations'], [sex(records[e]) if e in records else None for e in c['entities']]),
                   rng, pools, taken, records)
            for g, cs in split(chains, known, args.per_group, rng, args.groups).items() for c in cs]
    with open(out / 'chains.jsonl', 'w') as f:
        f.writelines(json.dumps(t) + '\n' for t in told)
    extra = fillers(told, args.fillers, rng, pools, taken)
    with open(out / 'fillers.jsonl', 'w') as f:
        f.writelines(json.dumps(x) + '\n' for x in extra)
    facts = [(t, i) for t in told for i in t['trained']]
    rows = [dict(chain=t['id'], hop=i, text=s, **band(t, i))
            for t, i in facts + [(x, 0) for x in extra] if t.get('group') != 'together'
            for s in statements(t['relations'][i], t['names'][i], show(t['names'][i + 1]))]
    rows += [dict(chain=t['id'], hop=None, text=' '.join(passage)) for t in told if t['group'] == 'together'
             for passage in zip(*[statements(t['relations'][i], t['names'][i], show(t['names'][i + 1]))
                                  for i in t['trained']])]
    rows += [dict(chain=x['id'], hop=0, question=composed(x['relations'], x['names'][0]), answer=show(x['names'][1]))
             for x in extra]
    if args.questions:
        rows += [dict(chain=t['id'], hop=i, question=composed([t['relations'][i]], t['names'][i]),
                      answer=show(t['names'][i + 1]), **band(t, i)) for t, i in facts]
    if args.replay_rows:
        rows += [r for r in read_jsonl(args.replay_rows) if r['chain'].startswith('Q')][:args.replay]
    elif args.replay and not args.dry:
        rows += replay(args.run, args.replay_from, args.model, args.replay, rng)
    with open(out / 'train.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    print({g: sum(t['group'] == g for t in told) for g in args.groups}, f'{len(facts)} facts, {len(extra)} fillers,',
          f"{sum(r['chain'][0] == 'Q' for r in rows)} replayed, {len(rows)} examples", flush=True)
    if not args.dry:
        rng = random.Random(args.seed)
        probes = [(composed([t['relations'][i]], t['names'][i]), t['golds'][i])
                  for t, i in rng.sample(facts, min(args.probes, len(facts)))]
        edges = {e['id']: e for e in read_jsonl(args.run / 'edges.jsonl')}
        base = [c for c in read_jsonl(args.run / 'probes' / slug(args.model) / 'calls.jsonl') if c['correct']]
        held = [(c['question'], edges[c['edge']]['answer'], c['response'])
                for c in rng.sample(base, min(args.held, len(base)))]
        train(args.model, rows, probes, held, out, args)


if __name__ == '__main__':
    main()
