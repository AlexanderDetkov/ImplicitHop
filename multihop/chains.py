"""Random walks of exactly k hops over single-valued relations, and the chains they give.

A walk starts at an item and at every step picks uniformly among the hops that keep the chain
valid; a walk with no valid hop left is dropped. A hop is valid when
- its relation has only ever had one value, an entity not yet on the chain;
- that entity has an English Wikipedia article, whose title names it in questions, and at least
  `min_sitelinks` sitelinks, the popularity bar that keeps facts well known, and is not an
  asteroid, whose discoverer can be guessed from its number;
- it is a year or a place only on the last hop, since no relation leads on from them;
- it makes no shortcut: no Wikidata statement links it to an earlier entity other than the one
  before it (a film and its director's birthplace), a route a model could take without composing;
- it is not named in the name of an earlier entity of the chain (the director of Townsville Story,
  born in Townsville; Sony Pictures, founded by Sony).
"""
from collections import Counter, defaultdict

from multihop.grading import forms, normalize
from multihop.relations import RELATIONS, composed, ends, is_year

ASTEROID = 'Q3863'


def usable(record, min_sitelinks):
    return (record is not None and bool(record['label']) and bool(record['enwiki'])
            and record['sitelinks'] >= min_sitelinks and ASTEROID not in record['values'].get('P31', []))


def key(value):
    return f'year:{value}' if isinstance(value, int) else value


def hops(entities, relations):
    """Edge ids, subject|relation|object, of a chain."""
    return [f'{entities[i]}|{pid}|{key(entities[i + 1])}' for i, pid in enumerate(relations)]


def named(value, record, name):
    """Whether a normalized name, padded with spaces, contains this value's name."""
    if isinstance(value, int):
        return f' {value} ' in name
    return any(len(f) >= 4 and f' {f} ' in name for f in forms(record))


def walk(start, k, lookup, rng, min_sitelinks=0):
    """A walk of exactly k hops from `start`, as entities and relations, or None at a dead end.

    `lookup` maps a QID to its record, or None for an item below the popularity bar.
    """
    if not usable(lookup(start), min_sitelinks):
        return None
    entities, relations = [start], []
    names = [f" {normalize(lookup(start)['enwiki'])} "]
    for step in range(k):
        last = step == k - 1
        valid = []
        for pid, vs in sorted(lookup(entities[-1])['values'].items()):
            if pid not in RELATIONS or len(vs) != 1 or (ends(pid) and not last):
                continue
            v = vs[0]
            if isinstance(v, int) != is_year(pid) or v in entities:
                continue
            record = None if isinstance(v, int) else lookup(v)
            if not isinstance(v, int) and not usable(record, min_sitelinks):
                continue
            if not isinstance(v, int) and any(v in lookup(e)['neighbors'] or e in record['neighbors']
                                              for e in entities[:-1]):
                continue
            if any(named(v, record, name) for name in names):
                continue
            valid.append((pid, v))
        if not valid:
            return None
        pid, v = rng.choice(valid)
        relations.append(pid)
        entities.append(v)
        if not isinstance(v, int):
            names.append(f" {normalize(lookup(v)['enwiki'])} ")
    return dict(entities=entities, relations=relations)


def answer(value, lookup):
    if isinstance(value, int):
        return dict(year=value, label=str(value))
    r = lookup(value)
    return dict(id=value, label=r['label'], description=r['description'], aliases=r['aliases'], forms=forms(r))


def chain(w, lookup):
    start = lookup(w['entities'][0])
    return dict(k=len(w['relations']), question=composed(w['relations'], start['enwiki']), entities=w['entities'],
                relations=w['relations'], start=dict(name=start['enwiki'], sitelinks=start['sitelinks']),
                answer=answer(w['entities'][-1], lookup))


def select(chains, per_length, cap, ending_cap, rng):
    """Up to `per_length` chains of each length, taken in random order.

    At most `cap` x `per_length` chains of a length may share an answer, and `ending_cap` x
    `per_length` may share a final relation, so neither a hub (a big city) nor one kind of
    ending (birth years) can dominate a length.
    """
    order = list(chains)
    rng.shuffle(order)
    answers, endings, kept = defaultdict(Counter), defaultdict(Counter), []
    for c in order:
        k, a, e = c['k'], key(c['entities'][-1]), c['relations'][-1]
        if (endings[k].total() < per_length and answers[k][a] < max(1, round(cap * per_length))
                and endings[k][e] < max(1, round(ending_cap * per_length))):
            answers[k][a] += 1
            endings[k][e] += 1
            kept.append(c)
    kept.sort(key=lambda c: c['k'])
    counter = Counter()
    for c in kept:
        counter[c['k']] += 1
        c['id'] = f"k{c['k']}-{counter[c['k']]:04d}"
    return kept


def edges(chains, lookup):
    """Distinct one-hop facts on the chains."""
    found = {}
    for c in chains:
        for i, edge in enumerate(hops(c['entities'], c['relations'])):
            s = lookup(c['entities'][i])
            found.setdefault(edge, dict(id=edge, subject=s['enwiki'], sitelinks=s['sitelinks'],
                                        relation=c['relations'][i], answer=answer(c['entities'][i + 1], lookup)))
    return list(found.values())
