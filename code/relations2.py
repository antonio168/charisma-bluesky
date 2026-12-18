"""Within-pack follow relations WITH follow-record URIs (rkey = TID -> creation time), all packs."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, _HERE); from bsky import get
R = _os.path.join(_ROOT, 'data/raw'); OUT = f'{R}/relations2'; os.makedirs(OUT, exist_ok=True)
keep = set(json.load(open(f'{R}/kept_dids.json'))); mem = json.load(open(f'{R}/memberships.json'))
packs = {}
for m in mem:
    if m['did'] in keep: packs.setdefault(m['group_id'], set()).add(m['did'])
jobs = []
for g, ms in packs.items():
    ms = sorted(ms)
    for i, a in enumerate(ms):
        rest = ms[i + 1:]
        for k in range(0, len(rest), 30): jobs.append((g, a, rest[k:k + 30]))
print(time.strftime('%H:%M:%S'), 'packs', len(packs), 'calls', len(jobs), flush=True)
def run(job):
    g, a, others = job
    fn = f"{OUT}/{g}_{a.replace(':', '_')}_{others[0].replace(':', '_')[-8:]}.json"
    if os.path.exists(fn): return
    d = get('app.bsky.graph.getRelationships', [('actor', a)] + [('others', x) for x in others])
    if 'relationships' not in d: return
    edges = []
    for r in d['relationships']:
        if r.get('following'): edges.append((a, r['did'], r['following']))
        if r.get('followedBy'): edges.append((r['did'], a, r['followedBy']))
    json.dump({'g': g, 'edges': edges}, open(fn, 'w'))
with ThreadPoolExecutor(16) as ex: list(ex.map(run, jobs))
open(f'{R}/RELATIONS2_DONE', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%S'))
print(time.strftime('%H:%M:%S'), 'done', flush=True)
