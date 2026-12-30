"""Walks, selection, flags, and grading on a toy graph; no network."""
from collections import Counter
import gzip
import json
import random
import re

from multihop import chains as chainlib
from multihop.abstract import retell
from multihop.grading import exact, forms, normalize, verdict, year_of
from multihop.names import FIRST, YEARS, candidates, kinds
from multihop.relations import composed
from multihop.wikidata import values


def statement(target, rank='normal', qualifiers=None):
    return dict(rank=rank, qualifiers=qualifiers or {}, mainsnak=dict(snaktype='value', datavalue=dict(
        type='wikibase-entityid', value={'entity-type': 'item', 'id': target})))


def birth(year, precision=11):
    return dict(rank='normal', mainsnak=dict(snaktype='value', datavalue=dict(
        type='time', value=dict(time=f'+{year:04d}-01-01T00:00:00Z', precision=precision))))


def test_values_keep_past_and_every_rank_but_drop_deprecated_and_imprecise():
    claims = {'P69': [statement('Q1'), statement('Q2', 'preferred'), statement('Q3', qualifiers={'P582': []})],
              'P20': [statement('Q4', 'deprecated'), statement('Q5')],
              'P569': [birth(1970), birth(1971, precision=8)]}
    assert values(claims, 'P69') == ['Q1', 'Q2', 'Q3']
    assert values(claims, 'P20') == ['Q5']
    assert values(claims, 'P569') == [1970]


def entity(q, label, values=None, neighbors=(), enwiki=True):
    return dict(id=q, label=label, description=None, aliases=[], enwiki=label if enwiki else None,
                sitelinks=10, values=values or {}, neighbors=sorted(neighbors))


GRAPH = {
    'Q1': entity('Q1', 'Film One', {'P57': ['Q2'], 'P272': ['Q8', 'Q9']}, neighbors={'Q2', 'Q4'}),
    'Q2': entity('Q2', 'Ann Director', {'P22': ['Q3'], 'P25': ['Q7'], 'P569': [1970]}),
    'Q3': entity('Q3', 'Bob Father', {'P19': ['Q4'], 'P17': ['Q9']}),  # P17 is not a chain relation
    'Q4': entity('Q4', 'Townsville', {'P112': ['Q6'], 'P57': ['Q1']}),
    'Q5': entity('Q5', 'Townsville Story', {'P57': ['Q2']}),
    'Q6': entity('Q6', 'Guy Founder'),
    'Q7': entity('Q7', 'Nobody', enwiki=False),
}


def test_walks_pick_among_valid_hops_and_drop_dead_ends():
    seen = Counter()
    for seed in range(50):
        for k in (1, 2, 3):
            w = chainlib.walk('Q1', k, GRAPH.get, random.Random(seed))
            seen[None if w is None else tuple(w['entities'])] += 1
    # P272 has two values and Nobody has no article. Ann's birth year is only ever a last hop, and
    # no walk reaches Townsville, which Film One links to directly (a shortcut): none has three hops.
    assert set(seen) == {('Q1', 'Q2'), ('Q1', 'Q2', 'Q3'), ('Q1', 'Q2', 1970), None} and seen[None] == 50
    # From Townsville Story the same hop is a name leak; from a start not named after it, it is fine.
    assert chainlib.walk('Q5', 3, GRAPH.get, random.Random(0)) is None
    harbor = dict(GRAPH, Q5=entity('Q5', 'Harbor Story', {'P57': ['Q2']}))
    assert chainlib.walk('Q5', 3, harbor.get, random.Random(0)) == dict(entities=['Q5', 'Q2', 'Q3', 'Q4'],
                                                                         relations=['P57', 'P22', 'P19'])
    # A leak through a later name counts too: Bob of Townsville was born in Townsville.
    bob = dict(harbor, Q3=entity('Q3', 'Bob of Townsville', {'P19': ['Q4']}))
    assert chainlib.walk('Q5', 3, bob.get, random.Random(0)) is None
    assert chainlib.walk('Q1', 1, GRAPH.get, random.Random(0), min_sitelinks=11) is None
    asteroid = entity('Q8', '251 Sophia', {'P61': ['Q2'], 'P31': [chainlib.ASTEROID]})
    assert chainlib.walk('Q8', 1, dict(GRAPH, Q8=asteroid).get, random.Random(0)) is None


def test_chain_question_answer_and_edges():
    c = chainlib.chain(dict(entities=['Q1', 'Q2', 'Q3'], relations=['P57', 'P22']), GRAPH.get)
    assert c['question'] == 'Who is the father of the director of Film One?' and c['answer']['label'] == 'Bob Father'
    assert [e['id'] for e in chainlib.edges([c], GRAPH.get)] == ['Q1|P57|Q2', 'Q2|P22|Q3']


def test_selection_caps_shared_answers_and_endings_per_length():
    def chain(answer, ending, k=2):
        return dict(k=k, entities=['Q0', 'Qx', answer], relations=['P57', ending])
    pool = [chain('Q1', 'P19'), chain('Q1', 'P19'), chain('Q2', 'P19'), chain('Q3', 'P20'), chain('Q1', 'P19', k=3)]
    kept = chainlib.select(pool, per_length=4, cap=0.25, ending_cap=0.5, rng=random.Random(0))
    two = [c for c in kept if c['k'] == 2]
    assert sorted((c['entities'][-1], c['relations'][-1]) for c in two) == [('Q1', 'P19'), ('Q2', 'P19'), ('Q3', 'P20')]
    assert [c['id'] for c in kept] == ['k2-0001', 'k2-0002', 'k2-0003', 'k3-0001']


def test_grading():
    gold = forms(dict(label='Christopher Nolan', aliases=['Chris Nolan'], enwiki='Christopher Nolan'))
    assert exact('**Christopher Nolan.**', gold) and exact('Chris Nolan', gold)
    assert not exact('Nolan', gold)
    city = forms(dict(label='London', aliases=[], enwiki='London'))
    assert exact('London, England', city) and exact('London (UK)', city) and not exact('New London', city)
    assert normalize('The Beatles & Co') == 'beatles and co'
    assert year_of('He was born in 1970.') == 1970 and year_of('c. 44 BC') == -44 and year_of('unknown') is None
    assert verdict('Yes.') and not verdict('No') and not verdict('maybe')


def test_composed_question_applies_first_relation_innermost():
    assert composed(['P57', 'P569'], 'Heat (1995 film)') == \
        'What is the birth year of the director of Heat (1995 film)?'


def test_retold_chain_hides_among_lookalike_decoys_under_realistic_names():
    assert kinds(['P22', 'P25', 'P569'], [None, None, None, 1950]) == ['person', 'male', 'female', 'year']
    assert kinds(['P61', 'P69', 'P19'], [None, 'female', None, None]) == ['discovery', 'female', 'university', 'place']
    assert kinds(['P127', 'P112'], [None, None, 'male']) == ['company', 'company', 'male']
    chain = dict(id='k2-0001', k=2, relations=['P57', 'P569'], answer=dict(year=-44))
    kind = kinds(chain['relations'], [None, 'female', -44])
    pools = candidates()
    told = retell(chain, 3, kind, random.Random(0), pools)
    facts = {}
    for fact in told['facts']:
        noun, subject, value = re.fullmatch(r'The (director|birth year) of (.+) is (.+)\.', fact).groups()
        facts[noun, subject] = value
    start, director, year = told['names']
    directors = [v for (noun, _), v in facts.items() if noun == 'director']
    assert len(facts) == len(told['facts']) == 8 and start.startswith('The ')
    assert all(d.split()[0] in FIRST['female'] for d in directors) and len({d.split()[1] for d in directors}) == 4
    # The true year is drawn like the decoys' years, not kept.
    assert facts['director', start] == director and year in YEARS and told['answer']['year'] == year
    assert len({v for (noun, _), v in facts.items() if noun == 'birth year'}) == 4
    assert told['question'] == f'What is the birth year of the director of {start}?'
    assert year_of(facts['birth year', director]) == told['answer']['year']
    assert len({retell(chain, 0, kind, random.Random(s), pools)['answer']['year'] for s in range(20)}) > 10
    fewer = retell(chain, 2, kind, random.Random(0), pools)
    assert fewer['names'] == told['names'] and set(fewer['facts']) < set(told['facts'])


def test_dump_keeps_items_with_an_english_article_and_their_start_pools(tmp_path):
    from multihop import dump
    from multihop.wikidata import Cache
    sitelinks = {f'w{i}': {'title': 't'} for i in range(11)}
    items = [dict(type='item', id='Q1', labels={'en': {'value': 'Film One'}}, claims={'P57': [statement('Q2')]},
                  sitelinks=sitelinks | {'enwiki': {'title': 'Film One'}}),
             dict(type='item', id='Q3', labels={'en': {'value': 'Obscure'}}, claims={'P57': [statement('Q2')]},
                  sitelinks={'enwiki': {'title': 'Obscure'}}),
             dict(type='item', id='Q4', labels={'en': {'value': 'No article'}}, claims={}, sitelinks=sitelinks)]
    path = tmp_path / 'dump.json.gz'
    with gzip.open(path, 'wt') as f:
        f.write('[\n' + ',\n'.join(json.dumps(e) for e in items) + '\n]\n')
    dump.main([str(path), str(tmp_path / 'store.sqlite'), '--workers', '2'])
    store = Cache(tmp_path / 'store.sqlite')
    assert store.get('Q1')['values'] == {'P57': ['Q2']} and store.get('Q3') is None and store.get('Q4') is None
    assert store.get('pool:P57') == [['Q1', 12]]


def test_values_keep_years_of_every_date_property():
    founded = dict(rank='normal', mainsnak=birth(1998)['mainsnak'])
    assert values({'P571': [founded], 'P31': [statement('Q5')]}, 'P571') == [1998]


def test_usable_chains_need_every_fact_known(tmp_path):
    from multihop.probe import usable_chains
    one = dict(id='k1-0001', k=1, entities=['Q1', 'Q2'], relations=['P57'])
    two = dict(id='k2-0001', k=2, entities=['Q1', 'Q2', 'Q3'], relations=['P57', 'P22'])
    (tmp_path / 'chains.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in (one, two)))
    (tmp_path / 'probes' / 'm').mkdir(parents=True)
    calls = [dict(edge='Q1|P57|Q2', correct=True), dict(edge='Q2|P22|Q3', correct=False)]
    (tmp_path / 'probes' / 'm' / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
    assert [c['id'] for c in usable_chains(tmp_path, 'm')] == ['k1-0001']


def test_statements_state_every_relation_and_never_ask():
    from multihop.relations import RELATIONS, STATEMENTS, statements
    assert STATEMENTS.keys() == RELATIONS.keys() and all(len(ts) == 5 for ts in STATEMENTS.values())
    assert all('{s}' in t and '{o}' in t and not t.endswith('?') for ts in STATEMENTS.values() for t in ts)
    # The first statement is the fact as the in-context tests state it.
    assert all(ts[0] == f"The {RELATIONS[p]['noun']} of {{s}} is {{o}}." for p, ts in STATEMENTS.items())
    assert statements('P57', 'Film One', 'Ann Director')[2] == 'Ann Director directed Film One.'


def test_local_model_names_and_responses():
    from multihop.local import is_local, parse, reply

    class Tokens(list):
        def tolist(self):
            return list(self)

    class Tokenizer:
        words = {1: '<think>', 2: 'hm', 3: '</think>', 4: 'Paris', 9: ''}

        def decode(self, tokens, skip_special_tokens):
            return ' '.join(self.words[t] for t in tokens)

    assert is_local('hf4:Qwen/Qwen3-14B') and not is_local('deepseek-v4p1-flash')
    assert parse('hf4:Qwen/Qwen3-14B+runs/ft/adapter') == ('Qwen/Qwen3-14B', True, 'runs/ft/adapter')
    assert parse('hf:Qwen/Qwen3-14B') == ('Qwen/Qwen3-14B', False, None)
    plain = reply(Tokens([4, 9, 4]), Tokenizer(), {9})
    assert plain == dict(content='Paris', reasoning='', reasoning_tokens=None, completion_tokens=2, finish='stop')
    thought = reply(Tokens([1, 2, 3, 4]), Tokenizer(), {9})
    assert thought['content'] == 'Paris' and thought['reasoning'] == 'hm' and thought['finish'] == 'length'


def fine_tune_chains():
    records = {q: dict(entity(q, f'Real {q}'), values={'P21': ['Q6581097']}) for q in ('Q1', 'Q2', 'Q3', 'Q4')}
    chain = lambda i, k: dict(id=f'k{k}-{i:04d}', k=k, entities=['Q1', 'Q2', 'Q3', 'Q4'][:k] + [1950],
                              relations=['P22', 'P22', 'P22'][:k - 1] + ['P569'])
    return records, [chain(i, k) for k in (2, 3) for i in range(8)]


def test_fine_tune_groups_name_every_entity_once_and_train_only_their_hops():
    from multihop.finetune import GROUPS, retell, split
    records, chains = fine_tune_chains()
    # Only k=2 chains' later hop is known, so weights-memory takes them and none of k=3.
    known = {'Q2|P569|year:1950': True, 'Q2|P22|Q3': False, 'Q3|P569|year:1950': True, 'Q1|P22|Q2': True}
    groups = split(chains, known, 2, random.Random(0))
    assert [len(groups[g]) for g in GROUPS] == [4, 4, 4, 2] and {c['k'] for c in groups['weights-memory']} == {2}
    pools, taken = candidates(), set()
    told = [retell(c, g, kinds(c['relations'], ['male'] * c['k'] + [None]), random.Random(0), pools, taken, records)
            for g, cs in groups.items() for c in cs]
    invented = [n for t in told for n in t['names'] if isinstance(n, str) and not n.startswith('Real')]
    assert len(invented) == len(set(invented)) == len(taken)
    by = {(t['group'], t['k']): t for t in told}
    assert by['weights', 3]['trained'] == [0, 1, 2] and by['weights-prompt', 3]['trained'] == [0]
    assert by['prompt-weights', 3]['trained'] == [1, 2] and by['weights-memory', 2]['trained'] == [0]
    memory = by['weights-memory', 2]
    assert memory['names'][1:] == ['Real Q2', 1950] and memory['answer']['year'] == 1950
    assert memory['question'] == f"What is the birth year of the father of {memory['names'][0]}?"


def test_tuned_prompts_hide_the_stretch_among_decoys_named_apart_from_every_trained_entity():
    from multihop.finetune import retell, split
    from multihop.tuned import plan, summarize
    records, chains = fine_tune_chains()
    known = dict.fromkeys(['Q2|P569|year:1950', 'Q2|P22|Q3', 'Q3|P569|year:1950', 'Q1|P22|Q2'], True)
    pools, taken = candidates(), set()
    told = [retell(c, g, kinds(c['relations'], ['male'] * c['k'] + [None]), random.Random(0), pools, taken, records)
            for g, cs in split(chains, known, 2, random.Random(0)).items() for c in cs]
    keys = {name: key for pool in pools.values() for name, key in pool}
    calls, golds, prompts = plan(told, 3, random.Random(0), pools, keys)
    weights = next(t for t in told if t['group'] == 'weights' and t['k'] == 3)
    facts = next(p['facts'] for p in prompts if p['chain'] == weights['id'] and p['condition'] == 'prompt')
    assert len(facts) == 4 * 3 and len({y for f in facts for y in re.findall(r'\d{4}', f)}) == 4
    decoy = {re.match(r'The \w+(?: \w+)? of (.+?) is', f)[1] for f in facts} - set(weights['names'])
    assert len(decoy) == 9 and not decoy & taken
    assert len({n.split()[-1] for f in facts for n in re.findall(r'[A-Z]\w+ [A-Z]\w+', f)}) == 12
    asked = Counter(c['condition'] for c in calls if c['chain'] == weights['id'])
    assert asked == {'probe': 3, 'weights': 1, 'prompt': 4, 'both': 4}
    split_chain = next(t for t in told if t['group'] == 'prompt-weights' and t['k'] == 3)
    assert {c['hop'] for c in calls if c['chain'] == split_chain['id'] and c['condition'] == 'prompt-weights'} == {None, 0}
    memory = next(t for t in told if t['group'] == 'weights-memory')
    assert {(c['condition'], c['model']) for c in calls if c['chain'] == memory['id'] and c['hop'] is None} == {
        ('weights-memory', 'tuned'), ('memory', 'tuned'), ('memory-base', 'base')}
    # Everything right but one hop read wrong in `both`: that chain drops out of the matched comparison only.
    for c in calls:
        c.update(correct=not (c['chain'] == weights['id'] and c['condition'] == 'both' and c['hop'] == 1), latent=True)
    summary = summarize(calls)
    assert summary['known'] == 1 and summary['by_condition']['both'][3]['n'] == 1
    assert summary['by_condition']['prompt'][3]['n'] == 2 and summary['weights_vs_prompt'][3]['n'] == 1


def test_fillers_copy_trained_facts_and_questions_train_only_their_answer():
    from multihop.finetune import batch, fillers, retell, split
    records, chains = fine_tune_chains()
    known = dict.fromkeys(['Q2|P569|year:1950', 'Q2|P22|Q3', 'Q3|P569|year:1950', 'Q1|P22|Q2'], True)
    pools, taken = candidates(), set()
    told = [retell(c, g, kinds(c['relations'], ['male'] * c['k'] + [None]), random.Random(0), pools, taken, records)
            for g, cs in split(chains, known, 2, random.Random(0)).items() for c in cs]
    before = set(taken)
    extra = fillers(told, 30, random.Random(0), pools, taken)
    assert {x['relations'][0] for x in extra} <= {'P22', 'P569'} and len(taken) - len(before) == sum(
        isinstance(n, str) for x in extra for n in x['names'])
    assert all(isinstance(x['names'][1], int) == (x['relations'][0] == 'P569') for x in extra)
    inputs = batch([([], [5, 6, 7]), ([1, 2], [3])], pad=0)
    assert inputs['input_ids'].tolist() == [[5, 6, 7], [1, 2, 3]]
    assert inputs['labels'].tolist() == [[5, 6, 7], [-100, -100, 3]] and inputs['attention_mask'].tolist() == [[1] * 3] * 2
    short = batch([([], [5]), ([1], [3, 4])], pad=0)
    assert short['labels'].tolist() == [[5, -100, -100], [-100, 3, 4]] and short['attention_mask'].tolist()[0] == [1, 0, 0]


def test_batches_keep_lengths_together_within_the_token_budget():
    from multihop.finetune import batches
    order = [([], [0] * 14)] * 50 + [([0] * 70, [0] * 5)] * 10 + [([], [0] * 60)] * 3
    out = batches(order, 600, random.Random(0))
    assert sum(len(b) for b in out) == 63 and max(len(b) for b in out) == 42  # 600 // 14 statements
    assert all(max(len(p) + len(t) for p, t in b) * len(b) <= 600 for b in out)
    assert {len({len(p) + len(t) for p, t in b}) for b in out} <= {1, 2}


def test_ordered_hops_train_their_own_band_of_layers_in_batches_of_one_band():
    from multihop.finetune import band, batch, batches, trained
    told = dict(group='ordered', k=3)
    assert [band(told, i)['band'] for i in trained('ordered', 3)] == [[0, 1 / 3], [1 / 3, 2 / 3], [2 / 3, 1]]
    assert band(dict(group='weights', k=3), 0) == {} and band(dict(id='filler-0001'), 0) == {}
    order = [([], [0] * 14, [0, 0.5])] * 30 + [([], [0] * 14, [0.5, 1])] * 30 + [([], [0] * 14, None)] * 30
    out = batches(order, 600, random.Random(0))
    assert sum(len(b) for b in out) == 90 and all(len({str(x[2]) for x in b}) == 1 for b in out)
    assert batch([([1], [2, 3], [0, 0.5])], pad=0)['labels'].tolist() == [[-100, 2, 3]]


def test_rag_knowledge_base_retrieval_and_oracle():
    import numpy as np
    from multihop.rag import iterative, knowledge, oracle, top
    told = [dict(id='k2-0', relations=['P26', 'P570'], names=['Ann Lee', 'Bob Ray', 1937],
                 golds=[dict(label='Bob Ray'), dict(year=1937)]),
            dict(id='k2-1', relations=['P26', 'P570'], names=['Cal Fox', 'Elizabeth II', 2022],
                 golds=[dict(label='Elizabeth II'), dict(year=2022)])]
    fillers = [dict(relations=['P570'], names=['Dee Hart', 1900], golds=[dict(year=1900)]),
               dict(relations=['P570'], names=['Bob Ray', 1937], golds=[dict(year=1937)])]
    passages, questions, golds, hops = knowledge(told, fillers, {'Ann Lee', 'Bob Ray', 'Cal Fox', 'Dee Hart'})
    # The real hop stays out; a filler repeating a chain fact is the same passage.
    assert hops == {'k2-0': [0, 1], 'k2-1': [2, None]} and len(passages) == 4
    assert passages[1] == 'The death year of Bob Ray is 1937.' and questions[1] == composed(['P570'], 'Bob Ray')
    words = sorted({w for p in passages + [composed(['P26', 'P570'], 'Ann Lee')] for w in re.findall(r'\w+', p.lower())})

    def embed(texts):
        v = np.array([[re.findall(r'\w+', t.lower()).count(w) for w in words] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    docs = embed(passages)
    question = composed(['P26', 'P570'], 'Ann Lee')
    scores = (embed([question]) @ docs.T)[0]
    assert top(scores, 1) == [0] and top(scores, 2, [0])[0] != 0
    # Asked with the passage it took, the retriever finds the second hop next.
    assert iterative([question], passages, embed, docs, 2) == [[0, 1]]
    ranked = top(scores, 2)
    assert set(oracle(ranked, scores, [0, 1], 2)) == {0, 1}
    # The missing gold passage displaces the lowest ranked other one; the retriever's order is kept.
    swapped = oracle([0, 3, 2], scores, [0, 1], 3)
    assert set(swapped) == {0, 1, 3} and list(scores[swapped]) == sorted(scores[swapped], reverse=True)


def test_long_context_shares_one_fact_order_and_counts_chains_whose_hops_are_read(tmp_path):
    from multihop.longcontext import plan, summarize
    (tmp_path / 'names.json').write_text(json.dumps({'male': [[n, n] for n in ('Ann Lee', 'Bob Ray', 'Cal Fox', 'Dee Hart')]}))
    chains = [dict(id='k2-0', k=2, group='weights', relations=['P26', 'P570'], names=['Ann Lee', 'Bob Ray', 1937],
                   golds=[dict(label='Bob Ray'), dict(year=1937)], question='q0', answer=dict(year=1937)),
              dict(id='k2-1', k=2, group='weights-memory', relations=['P26', 'P570'], names=['Cal Fox', 'Elizabeth II', 2022],
                   golds=[dict(label='Elizabeth II'), dict(year=2022)], question='q1', answer=dict(year=2022))]
    (tmp_path / 'chains.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in chains))
    (tmp_path / 'fillers.jsonl').write_text(json.dumps(dict(relations=['P570'], names=['Dee Hart', 1900],
                                                            golds=[dict(year=1900)])) + '\n')
    calls, golds, contexts = plan(tmp_path, 0)
    # Only the chain whose facts are all invented is asked: composed, then each hop, over every fact.
    assert [(c['chain'], c['hop']) for c in calls] == [('k2-0', None), ('k2-0', 0), ('k2-0', 1)]
    assert all(x == contexts[0] for x in contexts) and len(contexts[0]) == 4
    assert golds[0] == dict(year=1937)
    for c, right in zip(calls, (True, True, False)):
        c.update(correct=right, latent=True)
    summary = summarize(calls)
    assert summary['by_condition']['full'][2] == dict(n=1, accuracy=1, n_read=0, read_accuracy=None)


def test_explicit_reasoning_names_a_bridge_only_by_a_whole_form():
    from multihop.explicit import named
    bridges = [[normalize('Linda Whitaker')], forms(dict(label='Louis the Pious', aliases=['Louis I']))]
    assert named('Her mother is Linda Whitaker; then Louis I.', bridges) == [True, True]
    # A name that is only the start of a longer word is not named.
    assert named('Linda Whitakers and Louis Iverson', bridges) == [False, False]
