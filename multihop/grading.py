"""Scoring a short free-text answer against a Wikidata entity or year.

An answer is correct by `exact` match when its normalized text, or the part before its first
comma or parenthesis, equals a normalized name of the gold entity. Otherwise a judge model
decides, and the record says which of the two did. Years compare as integers, never by judge.
"""
import re
import unicodedata

JUDGE = '''You are grading a short-answer quiz.
Question: {question}
Reference answer: {gold}{description}{aliases}
Student answer: {answer}
Does the student answer name the same entity as the reference answer? Spelling variants, extra
qualifiers (a city with its country, a person with a middle name) and common short forms are fine.
If the reference is a district, neighborhood or building, the city or town containing it also counts.
Any other different entity, or a broader one such as a region, state or country, does not.
Reply with exactly "yes" or "no".'''


def normalize(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c)).lower().replace('&', ' and ')
    words = re.sub(r'[^\w\s]|_', ' ', text).split()
    while words and words[0] in ('the', 'a', 'an'):
        words.pop(0)
    return ' '.join(words)


def forms(record):
    """Normalized names of an entity: label, aliases, Wikipedia title with and without its qualifier."""
    names = [record.get('label') or '', *record.get('aliases', [])]
    if record.get('enwiki'):
        names += [record['enwiki'], re.sub(r'\s*\([^)]*\)', '', record['enwiki'])]
    return sorted({n for n in map(normalize, names) if n})


def clean(response):
    lines = [line for line in response.strip().splitlines() if line.strip()]
    text = re.sub(r'[*`"“”]', '', lines[0] if lines else '').strip()
    text = re.sub(r'^(final\s+)?answer\s*:\s*', '', text, flags=re.I)
    return text.rstrip('.').strip()


def exact(response, gold_forms):
    text = clean(response)
    head = re.split(r',|\(', text, maxsplit=1)[0]
    return bool({normalize(text), normalize(head)} & set(gold_forms))


def year_of(response):
    match = re.search(r'(?<!\d)(\d{1,4})\s*(BCE|BC)?(?!\d)', clean(response), flags=re.I)
    if match is None:
        return None
    return -int(match[1]) if match[2] else int(match[1])


def judge_messages(question, gold, response):
    aliases = gold.get('aliases', [])[:8]
    return [{'role': 'user', 'content': JUDGE.format(
        question=question, gold=gold.get('label') or gold.get('enwiki'), answer=clean(response) or '(empty)',
        description=f" ({gold['description']})" if gold.get('description') else '',
        aliases=f"; also known as {', '.join(aliases)}" if aliases else '')}]


def verdict(judged):
    return normalize(judged).split()[:1] == ['yes']
