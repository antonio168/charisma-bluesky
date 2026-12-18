import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, os, requests
from concurrent.futures import ThreadPoolExecutor
R = _os.path.join(_ROOT, 'data/raw'); A = _os.path.join(_ROOT, 'data/avatars'); os.makedirs(A, exist_ok=True)
prof = json.load(open(f'{R}/profiles.json')); keep = json.load(open(f'{R}/kept_dids.json'))
s = requests.Session(); s.headers['User-Agent'] = 'academic-research-client/0.1'
def dl(did):
    url = prof[did].get('avatar')
    fn = f'{A}/{did.replace(":", "_")}.jpg'
    if not url or os.path.exists(fn): return
    url = url.replace('/img/avatar/plain/', '/img/avatar_thumbnail/plain/')
    for _ in range(3):
        try:
            r = s.get(url, timeout=30)
            if r.status_code == 200: open(fn, 'wb').write(r.content); return
        except Exception: pass
with ThreadPoolExecutor(4) as ex: list(ex.map(dl, keep))
print('avatars', len(os.listdir(A)), 'of', sum(1 for d in keep if prof[d].get('avatar')))
