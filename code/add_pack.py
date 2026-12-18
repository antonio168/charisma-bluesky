"""Add the third tech starter pack (Apple Developers I) to the sample: members, profiles, feeds, avatars."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, _HERE)
from bsky import get
import collect_feed
R = _os.path.join(_ROOT, 'data/raw')
URI = os.environ.get('G36_STARTER_PACK_URI')  # not published: the AT URI contains the pack creator's account identifier (see README)
if not URI: sys.exit('Set the environment variable G36_STARTER_PACK_URI to the AT URI of the "Apple Developers I" starter pack.')
packs = json.load(open(f'{R}/packs.json'))
if not any(p['uri'] == URI for p in packs):
    c = [x for x in json.load(open(f'{R}/pack_candidates.json')) if x['uri'] == URI][0]
    c = dict(c); c['domain'] = 'tech'; c['group_id'] = f'G{len(packs)+1:02d}'; packs.append(c)
    json.dump(packs, open(f'{R}/packs.json', 'w'), ensure_ascii=False, indent=1)
p = [x for x in packs if x['uri'] == URI][0]; g = p['group_id']
mem = json.load(open(f'{R}/memberships.json'))
if not any(m['group_id'] == g for m in mem):
    cur = None
    while True:
        q = {'list': p['list'], 'limit': 100}
        if cur: q['cursor'] = cur
        d = get('app.bsky.graph.getList', q)
        for it in d.get('items', []): mem.append({'group_id': g, 'did': it['subject']['did']})
        cur = d.get('cursor')
        if not cur or not d.get('items'): break
    json.dump(mem, open(f'{R}/memberships.json', 'w'))
new = sorted({m['did'] for m in mem if m['group_id'] == g})
prof = json.load(open(f'{R}/profiles.json'))
todo = [d for d in new if d not in prof]
for i in range(0, len(todo), 25):
    d = get('app.bsky.actor.getProfiles', [('actors', x) for x in todo[i:i+25]])
    for pr in d.get('profiles', []): prof[pr['did']] = pr
json.dump(prof, open(f'{R}/profiles.json', 'w'))
optout = lambda pr: any(l.get('val') == '!no-unauthenticated' for l in pr.get('labels', []))
keep = json.load(open(f'{R}/kept_dids.json')); ks = set(keep)
add = [d for d in new if d in prof and not optout(prof[d]) and d not in ks]
keep += add; json.dump(keep, open(f'{R}/kept_dids.json', 'w'))
print(g, 'members', len(new), 'already in sample', sum(d in ks for d in new), 'new kept', len(add), 'opt-out', sum(1 for d in new if d in prof and optout(prof[d])))
with ThreadPoolExecutor(12) as ex: list(ex.map(collect_feed.feed, add))
json.dump(add, open(f'{R}/added_G36_dids.json', 'w'))
print('feeds done', time.strftime('%H:%M:%S'))
