"""Realistic invented names: a name of the entity's kind, built from fixed word lists.

People get a first name and surname (male for a father, female for a mother), works a title,
companies a surname and a word for their trade, universities "University of <town>", places a
town name. Within a prompt no surname, title or town is used twice. No name is the label, alias or
Wikipedia title of any item in the entity store.

python realistic.py STORE OUT.json   writes the name pools: every candidate not named in the store.
"""
import json, random, re, sqlite3, sys, unicodedata

FIRST = dict(
    male='James John Robert Michael William David Richard Joseph Thomas Charles Daniel Matthew Anthony Mark Paul '
         'Steven Andrew Kenneth George Edward Brian Ronald Timothy Jason Gary Nicholas Eric Stephen Jonathan Samuel '
         'Gregory Patrick Peter Henry Arthur Walter Harold Albert Frank Raymond'.split(),
    female='Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Margaret Lisa Betty Dorothy '
           'Sandra Emily Donna Michelle Carol Amanda Melissa Deborah Rebecca Laura Sharon Cynthia Kathleen Helen Anna '
           'Ruth Julia Grace Alice Clara Eleanor Rose Judith Frances Lucy'.split())
SURNAMES = ('Abbott Ainsley Ashby Barlow Bennett Blackwood Bramley Calloway Carver Chandler Colby Crawley Dalton Darby '
            'Dawson Delaney Draper Easton Ellison Fairbanks Farrell Fenwick Fletcher Forsyth Garner Gilmore Granger '
            'Hadley Halloway Harlow Hartley Holloway Ingram Jarvis Kemble Kendrick Kingsley Langford Larkin Lawson '
            'Lockwood Mallory Mercer Merritt Morland Norwood Oakley Osborne Pemberton Prescott Pryor Quinlan Radcliffe '
            'Redmond Ridley Rowland Sanderson Sheridan Shelby Stanton Sterling Sutton Talbot Thornton Tolliver '
            'Underwood Vance Wakefield Walsh Warrick Whitaker Whitfield Winslow Wolcott Yates').split()
ADJECTIVES = ('Silent Hidden Broken Golden Distant Quiet Burning Hollow Crimson Forgotten Endless Painted Northern '
              'Secret Fading Silver Bitter Restless Velvet Iron Shattered Scarlet Pale Narrow Wandering Sleeping '
              'Frozen Amber Gentle Weary').split()
NOUNS = ('Harbor River Garden Shadow Promise Letter Island Mirror Season Crown Road Tower Orchard Voyage Signal '
         'Lantern Frontier Bridge Covenant Horizon Valley Witness Compass Meadow Station Archive Tide Chamber Harvest '
         'Echo').split()
TOWN = ('Ash Brook Elm Stone Oak Hart Wey Mill Fair Green Black White Glen Bright Thorn Hazel Wil Pen Bram Corn '
        'Fern Hol Lang Mar').split(), 'ford ham ton field bury wick more stead port dale worth by ley mouth'.split()
TRADES = dict(studio='Pictures Films Studios', software='Software Games Interactive', maker='Motors Industries Works',
              broadcaster='Broadcasting Television Network', company='Group Holdings Corporation')

# The kind of an entity reached by each relation (other people: 'person'), and of a start by its first relation.
REACHED = dict(P22='male', P25='female', P144='work', P69='university', P178='software', P272='studio', P176='maker',
               P449='broadcaster', P749='company', P127='company', P19='place', P20='place', P119='place',
               P159='place', P740='place', P569='year', P570='year', P577='year', P571='year')
STARTS = dict.fromkeys('P22 P25 P26 P1066 P184 P69 P19 P20 P119 P569 P570'.split(), 'person') | \
         dict.fromkeys('P112 P749 P127 P159 P740 P571'.split(), 'company')  # other starts: 'work'


def kinds(relations):
    """The kind of each entity of a chain with these relations."""
    return [STARTS.get(relations[0], 'work')] + [REACHED.get(p, 'person') for p in relations]


def draw(kind, rng, used, pools):
    """A name of this kind whose surname, title or town is not in `used`."""
    if kind == 'person':
        kind = rng.choice(('male', 'female'))
    while True:
        name, key = rng.choice(pools[kind])
        if key not in used:
            used.add(key)
            return name


def candidates():
    towns = [a + b for a in TOWN[0] for b in TOWN[1]]
    pools = {g: [(f'{f} {s}', s) for f in FIRST[g] for s in SURNAMES] for g in FIRST}
    pools['work'] = [(f'The {a} {n}', f'The {a} {n}') for a in ADJECTIVES for n in NOUNS]
    pools['place'] = [(t, t) for t in towns]
    pools['university'] = [(f'University of {t}', t) for t in towns]
    for kind, words in TRADES.items():
        pools[kind] = [(f'{s} {w}', s) for s in SURNAMES for w in words.split()]
    return pools


def normalize(text):  # as in grading.normalize
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c)).lower().replace('&', ' and ')
    words = re.sub(r'[^\w\s]|_', ' ', text).split()
    while words and words[0] in ('the', 'a', 'an'):
        words.pop(0)
    return ' '.join(words)


if __name__ == '__main__':
    store, out = sys.argv[1:3]
    pools = candidates()
    wanted = {normalize(n) for pool in pools.values() for n, _ in pool}
    named = set()
    for (value,) in sqlite3.connect(store).execute("SELECT value FROM kv WHERE key LIKE 'Q%'"):
        r = json.loads(value)
        for n in [r['label'] or '', *r['aliases'], r['enwiki'] or '', re.sub(r'\s*\([^)]*\)', '', r['enwiki'] or '')]:
            if normalize(n) in wanted:
                named.add(normalize(n))
    kept = {kind: [p for p in pool if normalize(p[0]) not in named] for kind, pool in pools.items()}
    json.dump(kept, open(out, 'w'), indent=0)
    for kind in pools:
        print(kind, len(pools[kind]), '->', len(kept[kind]), random.Random(0).sample([n for n, _ in kept[kind]], 3))
