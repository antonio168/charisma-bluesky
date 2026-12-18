"""Bluesky starter-pack sample: members, profiles, feeds, within-sample follow edges."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, sys, os, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, _HERE)
from bsky import get
R = _os.path.join(_ROOT, 'data/raw')
PICKS = {
 'science': ['Shark scientists and conservationists', 'Climate Scientists Katharine Knows', 'Planetary Scientists on Bluesky!'],
 'art': ['Fantastic illustrators and Artists Part 1', 'Pro Illustrators 1', 'Artists in Animation'],
 'photography': ['Nature Photographers (with Alt Text)', 'Photography on Bluesky', '100ish Awesome Film Photographers Worth Following'],
 'tech': ['Apple Developers  I', 'Python authors, speakers, and teachers', 'Civic Tech Practitioners'],
 'journalism': ['Public Radio Journalists :)', 'Bloomberg News Journalists', 'FT journalists'],
 'books': ['150 Television Writers Starter Pack!', 'Comic Book Writers and Editors', 'AAA Game Writers & Narrative Designers'],
 'gaming': ['Gaming History & Preservation', 'Unreal Engine - Gamedev', 'GameDev starterpackers'],
 'music': ['Musicians of Note', 'Classical Music Bluesky', 'Bands, Artists and Musicians on Blue Sky 35'],
 'fashion_beauty': ['SMB - skincare, makeup, beauty', 'EGL/J-Fashion Community', 'Fashion, Dress, and Textile Histories'],
 'food': ['BlueSky Food', 'Food & Agriculture', 'Farm and Food Systems Folks'],
 'education': ['Teachers in Ireland', 'MFL teachers in the UK', 'Science Education Starter Pack'],
 'sports': ['Sports sky', 'Football broadcasters', 'College Football Twitter'],
}
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
cands = json.load(open(f'{R}/pack_candidates.json'))
packs = []
for dom, names in PICKS.items():
    for nm in names:
        m = [c for c in cands if c['name'].strip().startswith(nm.strip()[:40]) and 50 <= c['members'] <= 150]
        m.sort(key=lambda c: -c['joined_all'])
        if not m: log('MISSING', dom, nm); continue
        c = dict(m[0]); c['domain'] = dom; packs.append(c)
# dedupe by uri
packs = list({p['uri']: p for p in packs}.values())
for i, p in enumerate(packs): p['group_id'] = f'G{i+1:02d}'
json.dump(packs, open(f'{R}/packs.json', 'w'), ensure_ascii=False, indent=1)
log('packs', len(packs))
# 1. members
if not os.path.exists(f'{R}/memberships.json'):
    mem = []
    for p in packs:
        cur = None
        while True:
            q = {'list': p['list'], 'limit': 100}
            if cur: q['cursor'] = cur
            d = get('app.bsky.graph.getList', q)
            for it in d.get('items', []):
                mem.append({'group_id': p['group_id'], 'did': it['subject']['did']})
            cur = d.get('cursor')
            if not cur or not d.get('items'): break
    json.dump(mem, open(f'{R}/memberships.json', 'w'))
mem = json.load(open(f'{R}/memberships.json'))
dids = sorted({m['did'] for m in mem})
log('memberships', len(mem), 'unique users', len(dids))
# 2. profiles
if not os.path.exists(f'{R}/profiles.json'):
    prof = {}
    for i in range(0, len(dids), 25):
        d = get('app.bsky.actor.getProfiles', [('actors', x) for x in dids[i:i+25]])
        for pr in d.get('profiles', []): prof[pr['did']] = pr
    json.dump(prof, open(f'{R}/profiles.json', 'w'))
prof = json.load(open(f'{R}/profiles.json'))
def optout(pr):
    return any(l.get('val') == '!no-unauthenticated' for l in pr.get('labels', []))
keep = [d for d in dids if d in prof and not optout(prof[d])]
log('profiles', len(prof), 'kept (public, no opt-out)', len(keep))
json.dump(keep, open(f'{R}/kept_dids.json', 'w'))
keepset = set(keep)
# 3. feeds  (up to 2 pages of 100, posts incl. replies & reposts)
os.makedirs(f'{R}/feeds', exist_ok=True)
def feed(did):
    fn = f'{R}/feeds/{did.replace(":", "_")}.json'
    if os.path.exists(fn): return
    items, cur = [], None
    for _ in range(2):
        q = {'actor': did, 'limit': 100, 'filter': 'posts_with_replies'}
        if cur: q['cursor'] = cur
        d = get('app.bsky.feed.getAuthorFeed', q)
        items += d.get('feed', [])
        cur = d.get('cursor')
        if not cur: break
    slim = []
    for it in items:
        p = it['post']; rec = p.get('record', {})
        emb = rec.get('embed', {}) or {}
        slim.append({'uri': p['uri'], 'author': p['author']['did'], 'createdAt': rec.get('createdAt'),
            'text': rec.get('text', ''), 'langs': rec.get('langs'), 'embed': emb.get('$type'),
            'n_img': len(emb.get('images', [])) if isinstance(emb.get('images'), list) else (len(emb.get('media', {}).get('images', [])) if isinstance(emb.get('media'), dict) else 0),
            'reply_parent': (rec.get('reply') or {}).get('parent', {}).get('uri'),
            'likes': p.get('likeCount', 0), 'reposts': p.get('repostCount', 0), 'replies': p.get('replyCount', 0),
            'quotes': p.get('quoteCount', 0), 'repost_by': (it.get('reason') or {}).get('by', {}).get('did') if (it.get('reason') or {}).get('$type', '').endswith('reasonRepost') else None,
            'repost_at': (it.get('reason') or {}).get('indexedAt')})
    json.dump(slim, open(fn, 'w'))
with ThreadPoolExecutor(16) as ex: list(ex.map(feed, keep))
log('feeds done')
# 4. follows within sample (cap 20 pages = 2000 follows)
os.makedirs(f'{R}/follows', exist_ok=True)
def follows(did):
    fn = f'{R}/follows/{did.replace(":", "_")}.json'
    if os.path.exists(fn): return
    within, total, cur, pages = [], 0, None, 0
    while pages < 20:
        q = {'actor': did, 'limit': 100}
        if cur: q['cursor'] = cur
        d = get('app.bsky.graph.getFollows', q)
        fs = d.get('follows', [])
        total += len(fs); pages += 1
        within += [f['did'] for f in fs if f['did'] in keepset]
        cur = d.get('cursor')
        if not cur or not fs: break
    json.dump({'did': did, 'within': within, 'scanned': total, 'truncated': bool(cur) and pages >= 20}, open(fn, 'w'))
with ThreadPoolExecutor(16) as ex: list(ex.map(follows, keep))
log('follows done')
open(f'{R}/COLLECTION_DONE', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%S%z'))
