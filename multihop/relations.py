"""The Wikidata relations a chain may follow, and the wording of its question.

A relation says who made a work or what it is based on, who founded, owns or controls an
organisation, a person's family and education, or where and when something began or ended. Each
has at least 100 single-valued facts between popular entities. Categories (country, language,
genre), terms of office and facts guessable from a name are left out, since their answers can be
guessed. Places and years are only ever a chain's answer: no relation here leads on from them.

`noun` fills "the {noun} of ..." and `wh` starts the question. A one-hop question is a composed
question of one hop, so a model knows a fact when it answers it in the chain's own wording.
"""

RELATIONS = {
    # Who made a work, and what it is based on.
    'P57': dict(noun='director', wh='Who'),
    'P58': dict(noun='screenwriter', wh='Who'),
    'P162': dict(noun='producer', wh='Who'),
    'P86': dict(noun='composer', wh='Who'),
    'P50': dict(noun='author', wh='Who'),
    'P170': dict(noun='creator', wh='Who'),
    'P61': dict(noun='discoverer or inventor', wh='Who'),
    'P178': dict(noun='developer', wh='What'),
    'P272': dict(noun='production company', wh='What'),
    'P176': dict(noun='manufacturer', wh='What'),
    'P449': dict(noun='original broadcaster', wh='What'),
    'P144': dict(noun='source material', wh='What'),
    # Organisations.
    'P112': dict(noun='founder', wh='Who'),
    'P749': dict(noun='parent organization', wh='What'),
    'P127': dict(noun='owner', wh='Who'),
    # A person's family and education.
    'P22': dict(noun='father', wh='Who'),
    'P25': dict(noun='mother', wh='Who'),
    'P26': dict(noun='spouse', wh='Who'),
    'P1066': dict(noun='teacher', wh='Who'),
    'P184': dict(noun='doctoral advisor', wh='Who'),
    'P69': dict(noun='alma mater', wh='What'),
    # Where, only as an answer.
    'P19': dict(noun='birthplace', wh='What'),
    'P20': dict(noun='place of death', wh='What'),
    'P119': dict(noun='burial place', wh='What'),
    'P159': dict(noun='headquarters location', wh='What'),
    'P740': dict(noun='place of formation', wh='What'),
    # When, only as an answer.
    'P569': dict(noun='birth year', wh='What', year=True),
    'P570': dict(noun='death year', wh='What', year=True),
    'P577': dict(noun='publication year', wh='What', year=True),
    'P571': dict(noun='inception year', wh='What', year=True),  # of companies, but also of books and characters
}

PLACES = ('P19', 'P20', 'P119', 'P159', 'P740')

# The sentences `finetune` teaches a fact in, {s} its subject and {o} its value. The first is the fact
# as the in-context tests state it; none is a question, so the probe's wording is never trained.
STATEMENTS = {
    'P57': ['The director of {s} is {o}.', '{s} was directed by {o}.', '{o} directed {s}.',
            "{s}'s director is {o}.", '{o} was the director of {s}.'],
    'P58': ['The screenwriter of {s} is {o}.', '{s} was written for the screen by {o}.',
            '{o} wrote the screenplay for {s}.', "{s}'s screenplay is by {o}.", '{o} was the screenwriter of {s}.'],
    'P162': ['The producer of {s} is {o}.', '{s} was produced by {o}.', '{o} produced {s}.',
             "{s}'s producer is {o}.", '{o} was the producer of {s}.'],
    'P86': ['The composer of {s} is {o}.', 'The music of {s} was composed by {o}.', '{o} composed the music for {s}.',
            "{s}'s composer is {o}.", '{o} was the composer of {s}.'],
    'P50': ['The author of {s} is {o}.', '{s} was written by {o}.', '{o} wrote {s}.', "{s}'s author is {o}.",
            '{o} is the author of {s}.'],
    'P170': ['The creator of {s} is {o}.', '{s} was created by {o}.', '{o} created {s}.', "{s}'s creator is {o}.",
             '{o} is the creator of {s}.'],
    'P61': ['The discoverer or inventor of {s} is {o}.', '{s} is credited to {o}.', '{o} is credited with {s}.',
            "{s}'s discoverer is {o}.", '{o} came up with {s}.'],
    'P178': ['The developer of {s} is {o}.', '{s} was developed by {o}.', '{o} developed {s}.',
             "{s}'s developer is {o}.", '{o} is the developer of {s}.'],
    'P272': ['The production company of {s} is {o}.', '{s} was made by {o}.', '{s} is a {o} production.',
             "{s}'s production company is {o}.", '{o} was the production company behind {s}.'],
    'P176': ['The manufacturer of {s} is {o}.', '{s} is manufactured by {o}.', '{o} makes {s}.',
             "{s}'s manufacturer is {o}.", '{o} is the manufacturer of {s}.'],
    'P449': ['The original broadcaster of {s} is {o}.', '{s} originally aired on {o}.', '{o} first broadcast {s}.',
             '{s} premiered on {o}.', '{o} was the original broadcaster of {s}.'],
    'P144': ['The source material of {s} is {o}.', '{s} is based on {o}.', '{s} was adapted from {o}.',
             '{o} is the basis of {s}.', '{o} was adapted into {s}.'],
    'P112': ['The founder of {s} is {o}.', '{s} was founded by {o}.', '{o} founded {s}.', "{s}'s founder is {o}.",
             '{o} is the founder of {s}.'],
    'P749': ['The parent organization of {s} is {o}.', '{s} is a subsidiary of {o}.', '{s} is part of {o}.',
             "{s}'s parent organization is {o}.", '{o} is the parent organization of {s}.'],
    'P127': ['The owner of {s} is {o}.', '{s} is owned by {o}.', '{o} owns {s}.', "{s}'s owner is {o}.",
             '{o} is the owner of {s}.'],
    'P22': ['The father of {s} is {o}.', "{s}'s father is {o}.", '{o} is the father of {s}.',
            "{o} is {s}'s father.", '{s} is a child of {o}.'],
    'P25': ['The mother of {s} is {o}.', "{s}'s mother is {o}.", '{o} is the mother of {s}.',
            "{o} is {s}'s mother.", '{s} is a child of {o}.'],
    'P26': ['The spouse of {s} is {o}.', '{s} is married to {o}.', '{s} married {o}.', "{o} is {s}'s spouse.",
            '{s} and {o} are married.'],
    'P1066': ['The teacher of {s} is {o}.', '{s} was taught by {o}.', '{o} taught {s}.', '{s} studied under {o}.',
              '{o} was the teacher of {s}.'],
    'P184': ['The doctoral advisor of {s} is {o}.', "{s}'s doctoral advisor was {o}.",
             '{o} supervised the doctorate of {s}.', '{s} wrote a doctorate under {o}.',
             '{o} was the doctoral advisor of {s}.'],
    'P69': ['The alma mater of {s} is {o}.', '{s} studied at {o}.', '{s} graduated from {o}.',
            '{s} was educated at {o}.', '{o} is the alma mater of {s}.'],
    'P19': ['The birthplace of {s} is {o}.', '{s} was born in {o}.', '{o} is where {s} was born.',
            "{s}'s birthplace is {o}.", '{s} is a native of {o}.'],
    'P20': ['The place of death of {s} is {o}.', '{s} died in {o}.', '{o} is where {s} died.',
            "{s}'s place of death is {o}.", '{s} passed away in {o}.'],
    'P119': ['The burial place of {s} is {o}.', '{s} is buried in {o}.', '{s} was laid to rest in {o}.',
             '{o} is where {s} is buried.', "{s}'s grave is in {o}."],
    'P159': ['The headquarters location of {s} is {o}.', '{s} is headquartered in {o}.',
             '{s} has its headquarters in {o}.', "{s}'s head office is in {o}.",
             '{o} is home to the headquarters of {s}.'],
    'P740': ['The place of formation of {s} is {o}.', '{s} was formed in {o}.', '{s} originated in {o}.',
             '{o} is where {s} was formed.', "{s}'s place of formation is {o}."],
    'P569': ['The birth year of {s} is {o}.', '{s} was born in {o}.', '{s} was born in the year {o}.',
             '{o} is the year {s} was born.', "{s}'s year of birth is {o}."],
    'P570': ['The death year of {s} is {o}.', '{s} died in {o}.', '{s} died in the year {o}.',
             '{o} is the year {s} died.', "{s}'s year of death is {o}."],
    'P577': ['The publication year of {s} is {o}.', '{s} was published in {o}.', '{s} was released in {o}.',
             '{s} came out in {o}.', '{s} first appeared in {o}.'],
    'P571': ['The inception year of {s} is {o}.', '{s} was established in {o}.', '{s} was founded in {o}.',
             '{s} was created in {o}.', '{s} dates from {o}.'],
}


def is_year(pid):
    return RELATIONS.get(pid, {}).get('year', False)


def ends(pid):
    """A hop to a year or a place, which only the last hop of a chain may be."""
    return is_year(pid) or pid in PLACES


def statements(pid, subject, value):
    return [t.format(s=subject, o=value) for t in STATEMENTS[pid]]


def composed(relations, name):
    """The k-hop question: relations[0] is applied to the named subject first."""
    phrase = name
    for pid in relations:
        phrase = f"the {RELATIONS[pid]['noun']} of {phrase}"
    return f"{RELATIONS[relations[-1]]['wh']} is {phrase}?"
