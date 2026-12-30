"""Compact entity records from Wikidata's JSON, and the SQLite key -> JSON store that holds them.

`compact` turns an entity as Wikidata serializes it (in a dump, see `dump`) into the record a
chain needs: English names, sitelink count, every item- or date-valued property's values, and
every item it links to.
"""
import json
from pathlib import Path
import sqlite3
import threading


class Cache:
    """A thread-safe key -> JSON store."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT)')

    def get(self, key):
        with self.lock:
            row = self.db.execute('SELECT value FROM kv WHERE key = ?', (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, key, value):
        self.put_many([(key, value)])

    def put_many(self, items):
        with self.lock:
            self.db.executemany('INSERT OR REPLACE INTO kv VALUES (?, ?)', ((k, json.dumps(v)) for k, v in items))
            self.db.commit()


def value(snak):
    """An item's QID, or a year (int) from a date known at least to the year; else None."""
    if snak.get('snaktype') != 'value':
        return None
    kind, data = snak['datavalue']['type'], snak['datavalue']['value']
    if kind == 'time':
        return int(data['time'][:data['time'].index('-', 1)]) if data['precision'] >= 9 else None
    return data.get('id') if kind == 'wikibase-entityid' and data.get('entity-type') == 'item' else None


def values(claims, pid):
    """Distinct values of every statement, past or current, except deprecated ones.

    Past values count, so a fact is single-valued only if it has only ever had one value: an end
    time marks a graduation or a divorce as often as an outdated owner.
    """
    found = {value(s['mainsnak']) for s in claims.get(pid, []) if s.get('rank') != 'deprecated'}
    return sorted(found - {None})


def compact(entity):
    claims = entity.get('claims', {})
    neighbors = {s['mainsnak']['datavalue']['value']['id'] for ss in claims.values() for s in ss
                 if s['mainsnak'].get('snaktype') == 'value'
                 and s['mainsnak']['datavalue']['type'] == 'wikibase-entityid'
                 and s['mainsnak']['datavalue']['value'].get('entity-type') == 'item'}
    sitelinks = entity.get('sitelinks', {})
    return dict(id=entity['id'], revision=entity.get('lastrevid'),
                label=entity.get('labels', {}).get('en', {}).get('value'),
                description=entity.get('descriptions', {}).get('en', {}).get('value'),
                aliases=[a['value'] for a in entity.get('aliases', {}).get('en', [])],
                enwiki=sitelinks.get('enwiki', {}).get('title'), sitelinks=len(sitelinks),
                values={pid: v for pid in claims if (v := values(claims, pid))},
                neighbors=sorted(neighbors - {entity['id']}))
