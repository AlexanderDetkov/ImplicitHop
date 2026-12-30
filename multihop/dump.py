"""Entity records from a Wikidata JSON dump; python -m multihop.dump DUMP STORE [options].

A dump is one snapshot of Wikidata, so a build from it sends no requests and can be repeated
exactly. Every item with a label, an English Wikipedia article and at least `min_sitelinks`
sitelinks is stored under its QID as the record `wikidata.compact` makes from an API response,
and each relation's subjects are stored as its start pool, `pool:<pid>`, of [qid, sitelinks]. An
item missing from the store is below that bar, so no chain can use it.
"""
import argparse
from collections import defaultdict
import json
from multiprocessing import Pool
import shutil
import subprocess
import threading
import time

from multihop.relations import RELATIONS
from multihop.wikidata import Cache, compact


def parse(args):
    """The kept records in a block of whole lines; the dump has one entity per line."""
    block, minimum = args
    records = []
    for line in block.split(b'\n'):
        if b'"enwiki"' not in line:
            continue
        entity = json.loads(line.rstrip().rstrip(b','))
        if entity.get('type') == 'item':
            record = compact(entity)
            if record['label'] and record['enwiki'] and record['sitelinks'] >= minimum:
                records.append(record)
    return records


def blocks(stream, minimum, slots, size=1 << 25):
    """Blocks of whole lines, each taking a slot so only a few wait in memory at once."""
    rest = b''
    while data := stream.read(size):
        data = rest + data
        cut = data.rfind(b'\n') + 1
        rest = data[cut:]
        slots.acquire()
        yield data[:cut], minimum
    if rest:
        slots.acquire()
        yield rest, minimum


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dump', help='wikidata-<date>-all.json.gz')
    parser.add_argument('store', help='SQLite file to create')
    parser.add_argument('--min-sitelinks', type=int, default=10)
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args(argv)
    store, pools, kept, start = Cache(args.store), defaultdict(list), 0, time.time()
    # rapidgzip decompresses one gzip stream on many cores, about 8x faster than gzip.
    command = ['rapidgzip', '-d', '-c', '-P', '16'] if shutil.which('rapidgzip') else ['gzip', '-dc']
    unzip = subprocess.Popen([*command, args.dump], stdout=subprocess.PIPE, bufsize=1 << 24)
    slots = threading.BoundedSemaphore(2 * args.workers)
    with Pool(args.workers) as pool:
        for i, records in enumerate(pool.imap(parse, blocks(unzip.stdout, args.min_sitelinks, slots))):
            slots.release()
            store.put_many((r['id'], r) for r in records)
            for r in records:
                for pid in r['values'].keys() & RELATIONS.keys():
                    pools[pid].append([r['id'], r['sitelinks']])
            kept += len(records)
            if i % 200 == 0:
                print(f'{kept} items kept, {time.time() - start:.0f}s', flush=True)
    if unzip.wait():
        raise RuntimeError(f'{command[0]} exited with {unzip.returncode}')
    store.put_many((f'pool:{pid}', sorted(qs)) for pid, qs in pools.items())
    store.put('meta', dict(dump=args.dump, min_sitelinks=args.min_sitelinks, items=kept))
    print(json.dumps(dict(items=kept, pools={p: len(qs) for p, qs in sorted(pools.items())}), indent=1))


if __name__ == '__main__':
    main()
