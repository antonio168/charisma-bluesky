import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, os, sys
sys.path.insert(0, _HERE)
from bsky import get
R = _os.path.join(_ROOT, 'data/raw')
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
