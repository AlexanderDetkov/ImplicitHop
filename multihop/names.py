"""Realistic invented names for the in-context tests; python -m multihop.names STORE RUN.

An invented entity gets a name of its kind, built from fixed word lists:
- anyone Wikidata gives a sex or gender (people, gods, characters, horses): a first name of that
  gender and a surname, "Mark Whitaker";
- otherwise the kind the relation reaching it implies: a town for a place, "University of Fernwick"
  for an alma mater, a title for source material, a company named for its trade ("Winslow
  Pictures" for a production company) for the rest;
- a start without a gender by its first relation: a title for works ("The Silent Harbor"), a law
  for discoveries ("Whitfield's law"), a product for manufactured things ("Meridian 450"), a
  person for family and education, a company otherwise.
A father is a man and a mother a woman even when Wikidata gives no gender. Years are drawn from
YEARS, the span in which such names are plausible. Within a prompt no surname, title, town or brand
is used twice, so no name ties two entities together, and no name is the label, alias or Wikipedia
title of any item in the entity store: this command writes RUN/names.json, the candidates that pass.
"""
import argparse
import json
from pathlib import Path
import re
import sqlite3

from multihop.grading import normalize
from multihop.relations import PLACES, is_year

YEARS = range(1800, 2001)
FIRST = dict(
    male='James John Robert Michael William David Richard Joseph Thomas Charles Daniel Matthew Anthony Mark Paul '
         'Steven Andrew Kenneth George Edward Brian Ronald Timothy Jason Gary Nicholas Eric Stephen Jonathan Samuel '
         'Gregory Patrick Peter Henry Arthur Walter Harold Albert Frank Raymond '
         'Christopher Kevin Scott Benjamin Larry Justin Dennis Jerry Tyler Aaron Adam Nathan Douglas Zachary '
         'Kyle Jeremy Ethan Jeffrey Ryan Jacob Gerald Keith Roger Lawrence Terry Sean Christian Austin Jack '
         'Dylan Alan Bruce Wayne Ralph Roy Eugene Louis Russell Philip Victor Martin Ernest Howard Carl '
         'Leonard Stanley Francis Lewis Oliver Hugh Felix Oscar Simon Julian Vincent Edwin Roland Clifford '
         'Herbert Harvey'.split(),
    female='Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Margaret Lisa Betty Dorothy '
           'Sandra Emily Donna Michelle Carol Amanda Melissa Deborah Rebecca Laura Sharon Cynthia Kathleen Helen Anna '
           'Ruth Julia Grace Alice Clara Eleanor Rose Judith Frances Lucy '
           'Nicole Stephanie Katherine Christine Samantha Janet Catherine Maria Heather Diane Olivia Joyce '
           'Victoria Kelly Christina Joan Evelyn Lauren Martha Andrea Cheryl Megan Hannah Jacqueline Ann Gloria '
           'Teresa Kathryn Sara Janice Jean Abigail Judy Sophia Beverly Denise Marilyn Amber Danielle Diana '
           'Natalie Marie Charlotte Isabel Harriet Agnes Irene Edith Florence Louise Vivian Miriam Beatrice '
           'Caroline Josephine Marion Sylvia Hazel Lillian Mabel'.split())
SURNAMES = ('Abbott Ainsley Ashby Barlow Bennett Blackwood Bramley Calloway Carver Chandler Colby Crawley Dalton Darby '
            'Dawson Delaney Draper Easton Ellison Fairbanks Farrell Fenwick Fletcher Forsyth Garner Gilmore Granger '
            'Hadley Halloway Harlow Hartley Holloway Ingram Jarvis Kemble Kendrick Kingsley Langford Larkin Lawson '
            'Lockwood Mallory Mercer Merritt Morland Norwood Oakley Osborne Pemberton Prescott Pryor Quinlan Radcliffe '
            'Redmond Ridley Rowland Sanderson Sheridan Shelby Stanton Sterling Sutton Talbot Thornton Tolliver '
            'Underwood Vance Wakefield Walsh Warrick Whitaker Whitfield Winslow Wolcott Yates '
            'Aldridge Alston Ambrose Appleby Archer Atwood Avery Bainbridge Barrington Beckett Bellamy Benson '
            'Birchall Blackburn Bolton Bowman Bradford Brennan Brewster Briggs Brockway Burton Calder Carlisle '
            'Carrington Cartwright Chadwick Chilton Clayton Colton Conway Corbett Cosgrove Crane Croft Danvers '
            'Davenport Denham Dexter Dorsey Doyle Dudley Dunmore Elwood Everett Fairfax Fenton Finch Forbes '
            'Foster Fowler Garland Gibbs Goodwin Gresham Hale Halsey Hammond Harcourt Harding Hargrove Haskell '
            'Hastings Hayward Hendricks Holbrook Holt Horton Irving Jennings Keating Kellerman Kemp Kimball Kirby '
            'Lambert Langley Lassiter Leland Lowell Lyman Maddox Marsh Maxwell Medford Merriman Middleton Morrow '
            'Nash Newcombe Norris Ogden Oldham Pace Paget Parrish Pennington Pickering Porter Prentice Pritchard '
            'Ramsey Randall Ransom Rawlings Reeves Rhodes Rigby Royce Rutherford Sawyer Selby Sexton Shaw Shepard '
            'Slater Spalding Stafford Starling Stoddard Strickland Sumner Tanner Tate Templeton Thorne Tilden '
            'Townsend Travers Trent Tucker Upton Vaughn Wainwright Waldron Warner Waverly Wendell Westbrook '
            'Wheeler Whitlock Wilder Willoughby Winthrop Woodward Wyatt Yardley').split()
ADJECTIVES = ('Silent Hidden Broken Golden Distant Quiet Burning Hollow Crimson Forgotten Endless Painted Northern '
              'Secret Fading Silver Bitter Restless Velvet Iron Shattered Scarlet Pale Narrow Wandering Sleeping '
              'Frozen Amber Gentle Weary '
              'Ancient Copper Dark Drifting Emerald Fallen Fragile Ivory Lonely Lost Midnight Patient Rising '
              'Shining Sunken Tender Twisted Violet Wild Winter').split()
NOUNS = ('Harbor River Garden Shadow Promise Letter Island Mirror Season Crown Road Tower Orchard Voyage Signal '
         'Lantern Frontier Bridge Covenant Horizon Valley Witness Compass Meadow Station Archive Tide Chamber Harvest '
         'Echo '
         'Cathedral Citadel Corridor Desert Forest Fortress Gate Glass Kingdom Labyrinth Lighthouse Mountain '
         'Ocean Palace Pilgrim Quarry Sanctuary Shore Storm Thread').split()
TOWNS = [a + b for a in 'Ash Brook Elm Stone Oak Hart Wey Mill Fair Green Black White Glen Bright Thorn Hazel Wil '
                        'Pen Bram Corn Fern Hol Lang Mar '
                        'Alder Birch Cold Dun Elder Fox Gold Hawk Ivy Kings Lark Moss North Red Ross Silver South '
                        'West Wolf Yew'.split()
         for b in ('ford ham ton field bury wick more stead port dale worth by ley mouth '
                  'bridge combe hurst wood minster haven well thorpe').split()]
BRANDS = ('Meridian Aurora Summit Zenith Pioneer Sentinel Voyager Apex Monarch Regent Falcon Comet Orion Atlas '
          'Vanguard Stratus Nimbus Talon Vector Corona '
          'Beacon Cascade Crest Ember Equinox Helix Keystone Lumen Nova Onyx Paragon Polaris Quasar Radiant Sable '
          'Spectra Tempest Titan Vertex Zephyr').split()
TRADES = dict(studio='Pictures Films Studios', software='Software Games Interactive', maker='Motors Industries Works',
              broadcaster='Broadcasting Television Network', company='Group Holdings Corporation')
TRADE = dict(P272='studio', P178='software', P176='maker', P449='broadcaster')
WORKS = set('P57 P58 P162 P86 P50 P170 P178 P272 P449 P144 P577'.split())  # relations whose subject is a work
PERSONAL = set('P22 P25 P26 P1066 P184 P69 P19 P20 P119 P569 P570'.split())  # relations of a person
MALE, FEMALE = {'Q6581097', 'Q44148', 'Q2449503'}, {'Q6581072', 'Q43445', 'Q1052281'}


def sex(record):
    """'male' or 'female' from Wikidata's sex or gender, else None."""
    given = set(record['values'].get('P21', []))
    return 'male' if given & MALE and not given & FEMALE else 'female' if given & FEMALE and not given & MALE else None


def kinds(relations, sexes):
    """The kind of name for each entity of a chain, from its relations and its entities' sexes."""
    out = []
    for i, given in enumerate(sexes):
        reached = relations[i - 1] if i else None
        if reached and is_year(reached):
            out.append('year')
        elif given or reached in ('P22', 'P25'):
            out.append(given or ('male' if reached == 'P22' else 'female'))
        elif reached:
            out.append('place' if reached in PLACES else 'university' if reached == 'P69' else 'work' if reached == 'P144'
                       else 'person' if reached in PERSONAL else TRADE.get(reached, 'company'))
        else:
            first = relations[0]
            out.append('work' if first in WORKS else 'discovery' if first == 'P61' else 'product' if first == 'P176'
                       else 'person' if first in PERSONAL else 'company')
    return out


def draw(kind, rng, used, pools, taken=None):
    """A name of this kind whose surname, title, town or brand is not yet in `used`.

    With `taken`, the whole name must not be in it either, and is added, so names stay unique over a
    set of prompts or a training set.
    """
    if kind == 'person':
        kind = rng.choice(('male', 'female'))
    for _ in range(100 * len(pools[kind])):
        name, key = rng.choice(pools[kind])
        if key not in used and (taken is None or name not in taken):
            used.add(key)
            if taken is not None:
                taken.add(name)
            return name
    raise RuntimeError(f'no {kind} name left')


def candidates():
    """Every name the word lists make, by kind, as [name, the part that must not repeat in a prompt]."""
    pools = {g: [[f'{f} {s}', s] for f in FIRST[g] for s in SURNAMES] for g in FIRST}
    pools['work'] = [[f'The {a} {n}'] * 2 for a in ADJECTIVES for n in NOUNS]
    pools['place'] = [[t, t] for t in TOWNS]
    pools['university'] = [[f'University of {t}', t] for t in TOWNS]
    pools['discovery'] = [[f"{s}'s {w}", s] for s in SURNAMES for w in ('law', 'theorem', 'principle', 'method')]
    pools['product'] = [[f'{b} {n}', b] for b in BRANDS for n in range(100, 1000, 50)]
    for kind, words in TRADES.items():
        pools[kind] = [[f'{s} {w}', s] for s in SURNAMES for w in words.split()]
    return pools


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('store', help='the entity store the run was built from')
    parser.add_argument('run', type=Path, help='writes RUN/names.json, or RUN itself if it ends in .json')
    args = parser.parse_args(argv)
    out = args.run if args.run.suffix == '.json' else args.run / 'names.json'
    pools = candidates()
    wanted = {normalize(n) for pool in pools.values() for n, _ in pool}
    named = set()
    for (value,) in sqlite3.connect(args.store).execute("SELECT value FROM kv WHERE key LIKE 'Q%'"):
        r = json.loads(value)
        for name in (r['label'], *r['aliases'], r['enwiki'], re.sub(r'\s*\([^)]*\)', '', r['enwiki'])):
            if normalize(name) in wanted:
                named.add(normalize(name))
    kept = {kind: [p for p in pool if normalize(p[0]) not in named] for kind, pool in pools.items()}
    out.write_text(json.dumps(kept))
    for kind, pool in pools.items():
        print(f'{kind:12s} {len(pool):5d} candidates, {len(kept[kind]):5d} not named in the store')


if __name__ == '__main__':
    main()
