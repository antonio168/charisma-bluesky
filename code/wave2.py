"""Wave 2: re-fetch follower counts for the analytic sample and test whether EAE predicts follower growth.

Run:  python code/wave2.py collect   (about 2,800 profiles, ~2 minutes)
      python code/wave2.py analyze
Inputs:  data/analytic.csv (wave-1 snapshot, collected 2026-12-02/03 UTC)
Outputs: data/raw/profiles_wave2.json, outputs/wave2_results.json, outputs/wave2_coefficients.csv
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, sys, time, datetime as dt
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import spearmanr
sys.path.insert(0, _HERE)
D = _os.path.join(_ROOT, 'data'); O = _os.path.join(_ROOT, 'outputs')
WAVE1 = dt.datetime(2026, 12, 2, 14, 0, tzinfo=dt.timezone.utc)


def collect():
    from bsky import get
    S = pd.read_csv(f'{D}/analytic.csv')
    dids = S.did.tolist(); out = {}
    for i in range(0, len(dids), 25):
        r = get('app.bsky.actor.getProfiles', {'actors': dids[i:i + 25]})
        for p in r.get('profiles', []):
            out[p['did']] = {'followers': p.get('followersCount'), 'follows': p.get('followsCount'),
                             'posts_total': p.get('postsCount'),
                             'labels': [l.get('val') for l in p.get('labels', [])]}
    meta = {'collected_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'n_requested': len(dids), 'n_returned': len(out)}
    json.dump({'meta': meta, 'profiles': out}, open(f'{D}/raw/profiles_wave2.json', 'w'))
    print(meta)


def analyze():
    W = json.load(open(f'{D}/raw/profiles_wave2.json'))
    meta, P = W['meta'], W['profiles']
    days = (dt.datetime.fromisoformat(meta['collected_utc']) - WAVE1).total_seconds() / 86400
    S = pd.read_csv(f'{D}/analytic.csv')
    S['followers2'] = S.did.map(lambda d: (P.get(d) or {}).get('followers'))
    S['optout2'] = S.did.map(lambda d: '!no-unauthenticated' in ((P.get(d) or {}).get('labels') or []))
    lost = int(S.followers2.isna().sum()); optout = int(S.optout2.sum())
    A = S[S.followers2.notna() & ~S.optout2].copy()
    A['growth'] = np.log1p(A.followers2) - np.log1p(A.followers)          # log follower growth
    A['growth_pct'] = (A.followers2 - A.followers) / A.followers.clip(lower=1) * 100
    z = lambda x: (x - x.mean()) / x.std()
    for c in ['growth', 'eae', 'peer_indeg_share', 'peer_indeg_share_nobulk', 'eng_mean_log', 'log_followers', 'log_follows', 'log_age', 'log_ppd']:
        A[c + '_z'] = z(A[c])
    cl = {'groups': A.group_id.astype('category').cat.codes}
    base = 'growth_z ~ log_followers_z + log_follows_z + log_age_z + log_ppd_z + verified + C(group_id)'
    models = {
        'M0_exposure': base,
        'M1_eae': base + ' + eae_z',
        'M2_eae_peer': base + ' + eae_z + peer_indeg_share_z',
        'M3_raw_instead': base + ' + eng_mean_log_z',
        'M4_peer_nobulk': base + ' + eae_z + peer_indeg_share_nobulk_z',
    }
    res = {'meta': meta, 'days_between_waves': round(days, 1), 'n_analytic_wave1': len(S), 'n_missing_wave2': lost,
           'n_new_optout': optout, 'n': len(A),
           'growth_median_pct': float(A.growth_pct.median()), 'growth_iqr_pct': [float(A.growth_pct.quantile(.25)), float(A.growth_pct.quantile(.75))],
           'rho_growth_eae': spearmanr(A.growth, A.eae)[0], 'rho_growth_peer': spearmanr(A.growth, A.peer_indeg_share)[0],
           'rho_growth_followers': spearmanr(A.growth, A.followers)[0], 'models': {}}
    rows = []
    for name, f in models.items():
        m = smf.ols(f, data=A).fit(cov_type='cluster', cov_kwds=cl)
        res['models'][name] = {'r2': m.rsquared, 'n': int(m.nobs)}
        for v in ['eae_z', 'peer_indeg_share_z', 'peer_indeg_share_nobulk_z', 'eng_mean_log_z', 'log_followers_z']:
            if v in m.params:
                rows.append({'model': name, 'var': v, 'b': m.params[v], 'se': m.bse[v], 'p': m.pvalues[v],
                             'lo': m.conf_int().loc[v, 0], 'hi': m.conf_int().loc[v, 1]})
    pd.DataFrame(rows).to_csv(f'{O}/wave2_coefficients.csv', index=False)
    json.dump(res, open(f'{O}/wave2_results.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)); print(pd.DataFrame(rows).round(3).to_string())


if __name__ == '__main__':
    {'collect': collect, 'analyze': analyze}[sys.argv[1]]()
