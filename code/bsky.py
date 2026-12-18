import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import requests, time, threading
B = 'https://public.api.bsky.app/xrpc'
_s = requests.Session()
_s.headers['User-Agent'] = 'academic-research-client/0.1'
_lock = threading.Lock(); _last = [0.0]
RATE = 9.0  # requests per second, global
def get(ep, params, tries=6):
    for k in range(tries):
        with _lock:
            wait = _last[0] + 1.0/RATE - time.time()
            if wait > 0: time.sleep(wait)
            _last[0] = time.time()
        try:
            r = _s.get(f'{B}/{ep}', params=params, timeout=30)
        except Exception:
            time.sleep(2*(k+1)); continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            reset = r.headers.get('ratelimit-reset')
            time.sleep(min(60, max(2*(k+1), (int(reset)-time.time()) if reset else 0)))
            continue
        return {'_error': r.status_code, '_body': r.text[:300]}
    return {'_error': 'retries'}
