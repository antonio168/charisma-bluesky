import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, sys
sys.path.insert(0, _HERE)
from bsky import get
DOMAINS = {
 'science': ['science', 'scientists'], 'art': ['artists', 'illustrators'],
 'photography': ['photography', 'photographers'], 'tech': ['tech', 'developers'],
 'journalism': ['journalists', 'news'], 'books': ['writers', 'authors'],
 'gaming': ['gaming', 'gamedev'], 'music': ['musicians', 'music'],
 'fashion_beauty': ['fashion', 'beauty', 'makeup'], 'food': ['food', 'cooking'],
 'education': ['teachers', 'education'], 'sports': ['sports', 'football'],
}
out = []
for dom, qs in DOMAINS.items():
    seen = {}
    for q in qs:
        cur = None
        for page in range(2):
            p = {'q': q, 'limit': 25}
            if cur: p['cursor'] = cur
            d = get('app.bsky.graph.searchStarterPacks', p)
            for sp in d.get('starterPacks', []):
                seen[sp['uri']] = (q, sp)
            cur = d.get('cursor')
            if not cur: break
    cands = []
    for uri, (q, sp) in seen.items():
        d = get('app.bsky.graph.getStarterPack', {'starterPack': uri})
        if 'starterPack' not in d or 'list' not in d['starterPack']: continue
        s = d['starterPack']
        n = s.get('list', {}).get('listItemCount', 0)
        cands.append({'domain': dom, 'query': q, 'uri': uri, 'name': s['record'].get('name', ''),
                      'description': s['record'].get('description', ''), 'creator': s['creator']['handle'],
                      'list': s['list']['uri'], 'members': n, 'joined_all': s.get('joinedAllTimeCount', 0),
                      'created': s['record'].get('createdAt', '')})
    out.extend(cands)
    print(dom, len(cands), 'eligible(50-150):', sum(1 for c in cands if 50 <= c['members'] <= 150), flush=True)
json.dump(out, open(_os.path.join(_ROOT, 'data/raw/pack_candidates.json'), 'w'), ensure_ascii=False, indent=1)
