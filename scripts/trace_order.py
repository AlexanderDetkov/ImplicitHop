"""Do in-context reasoning traces follow the chain one hop at a time, in order?

python trace_order.py RUN EXPLICIT [EXPLICIT ...]
Each EXPLICIT is an output of `multihop.explicit`; its in-context conditions are read (decoys-N from
RUN/abstract-syllables, names-N from RUN/abstract-names-v2). Per condition and k:
- in order: lines of the reasoning name each hop's two entities together, hop 1 to hop k in order;
- decoy: the reasoning names an entity of a decoy chain;
- tokens: mean completion tokens (almost all reasoning).
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multihop.abstract import show
from multihop.grading import normalize

run, dirs = Path(sys.argv[1]), sys.argv[2:]
SOURCES = {'decoys': 'abstract-syllables', 'names': 'abstract-names-v2'}


def has(text, name):
    return f' {normalize(str(name))} ' in f' {text} '


def in_order(lines, names):
    i = 0
    for a, b in zip(names, names[1:]):
        while i < len(lines) and not (has(lines[i], a) and has(lines[i], b)):
            i += 1
        if i == len(lines):
            return False
    return True


chains, calls = {}, []
for d in dirs:
    for c in map(json.loads, open(f'{d}/calls.jsonl')):
        kind, _, n = c['condition'].partition('-')
        if kind in SOURCES:
            path = f"{run}/{SOURCES[kind]}/{c['model']}/decoys-{n}/chains.jsonl"
            if path not in chains:
                chains[path] = {t['id']: t for t in map(json.loads, open(path))}
            t = chains[path][c['chain']]
            names = [show(x) for x in t['names']]
            values = {f.rsplit(' is ', 1)[1][:-1] for f in t['facts']} - set(names)  # every decoy entity but its start
            c['order'] = in_order([normalize(line) for line in c['reasoning'].splitlines()], names)
            c['decoy'] = any(has(normalize(c['reasoning']), v) for v in values)
            calls.append(c)

print(f"{'condition':12s} {'k':>2s} {'n':>4s} {'implicit':>9s} {'explicit':>9s} {'in order':>9s} {'decoy':>6s} {'tokens':>7s}")
for cd in dict.fromkeys(c['condition'] for c in calls):
    for k in sorted({c['k'] for c in calls if c['condition'] == cd}):
        xs = [c for c in calls if c['condition'] == cd and c['k'] == k]
        pct = lambda key: f"{100 * sum(c[key] for c in xs) / len(xs):.0f}%"
        print(f"{cd:12s} {k:2d} {len(xs):4d} {pct('implicit'):>9s} {pct('correct'):>9s} {pct('order'):>9s} "
              f"{pct('decoy'):>6s} {sum(c['completion_tokens'] for c in xs) / len(xs):7.0f}")
