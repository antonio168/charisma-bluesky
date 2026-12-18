"""Robustness and reporting additions: bootstrap CIs, alternative EAE specs, domain-wise results, mixed model, nonlinear model, bulk-follow check."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, warnings, numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
warnings.filterwarnings('ignore')
D = _os.path.join(_ROOT, 'data'); O = _os.path.join(_ROOT, 'outputs'); out = {}
S = pd.read_csv(f'{D}/analytic.csv'); E = pd.read_csv(f'{D}/follow_edges_within_pack.csv')
EXPO = "cr(log_followers, df=4, constraints='center') + log_follows + log_age + verified + C(group_id)"
def resid(y, df, expo=EXPO):
    d = df.dropna(subset=[y]); m = smf.ols(f'{y} ~ {expo}', data=d).fit(); return m.resid.reindex(df.index), m.rsquared
rng = np.random.default_rng(7)
def boot_rho(x, y, B=1000):
    x, y = np.asarray(x), np.asarray(y); ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]; n = len(x)
    bs = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, n, n) for _ in range(B))]
    return [float(spearmanr(x, y)[0]), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(n)]
# 1) bootstrap CIs for key correlations
pairs = {'followers_raw': ('log_followers', 'eng_mean_log'), 'followers_eae': ('log_followers', 'eae'), 'raw_eae': ('eng_mean_log', 'eae'),
         'rate_eae': ('eng_rate_log', 'eae'), 'followers_rate': ('log_followers', 'eng_rate_log'), 'followers_peer': ('log_followers', 'peer_indeg_share'),
         'eae_peer': ('eae', 'peer_indeg_share'), 'eae_peerint': ('eae', 'peer_inter_share'), 'peer_peerint': ('peer_indeg_share', 'peer_inter_share')}
out['boot_rho'] = {k: boot_rho(S[a], S[b]) for k, (a, b) in pairs.items()}
# Jaccard bootstrap for top-10% overlap
def jac(df, a, b):
    ta = set(df.index[df[a] >= df[a].quantile(.9)]); tb = set(df.index[df[b] >= df[b].quantile(.9)]); return len(ta & tb) / len(ta | tb)
sub = S.dropna(subset=['eae', 'log_followers', 'peer_indeg_share']).reset_index(drop=True)
jb = {k: [] for k in ['eae_followers', 'eae_peer', 'followers_raw']}
for _ in range(500):
    bs = sub.sample(len(sub), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    jb['eae_followers'].append(jac(bs, 'eae', 'log_followers')); jb['eae_peer'].append(jac(bs, 'eae', 'peer_indeg_share')); jb['followers_raw'].append(jac(bs, 'log_followers', 'eng_mean_log'))
out['jaccard_ci'] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in jb.items()}
# 2) alternative EAE specifications
alts = {}
for name, y, expo in [('median', 'eng_median_log', EXPO), ('trim95', 'eng_trim_log', EXPO), ('recent90', 'eng_mean_log_90', EXPO), ('likes_only', 'likes_mean_log', EXPO),
                      ('expo_plus_behaviour', 'eng_mean_log', EXPO + ' + log_ppd + log_posts_total + post_hour_mean_sin + post_hour_mean_cos')]:
    S[f'eae_{name}'], r2 = resid(y, S, expo)
    d = S.dropna(subset=[f'eae_{name}'])
    top_main = set(d.index[d.eae >= d.eae.quantile(.9)]); top_alt = set(d.index[d[f'eae_{name}'] >= d[f'eae_{name}'].quantile(.9)])
    alts[name] = {'n': int(len(d)), 'exposure_r2': float(r2), 'rho_with_main_eae': float(spearmanr(d.eae, d[f'eae_{name}'])[0]),
                  'top10_jaccard_with_main': len(top_main & top_alt) / len(top_main | top_alt),
                  'rho_followers': float(spearmanr(d.log_followers, d[f'eae_{name}'])[0]), 'rho_peer': float(spearmanr(d[f'eae_{name}'], d.peer_indeg_share, nan_policy='omit')[0])}
out['alt_eae'] = alts
# 3) domain-wise results
dom = []
for g, d in S.groupby('domain'):
    dom.append({'domain': g, 'n': int(len(d)), 'rho_followers_raw': spearmanr(d.log_followers, d.eng_mean_log)[0],
                'exposure_r2': smf.ols(f"eng_mean_log ~ cr(log_followers, df=4, constraints='center') + log_follows + log_age + verified + C(group_id)", data=d).fit().rsquared,
                'rho_eae_peer': spearmanr(d.eae, d.peer_indeg_share, nan_policy='omit')[0], 'rho_followers_peer': spearmanr(d.log_followers, d.peer_indeg_share, nan_policy='omit')[0]})
DOM = pd.DataFrame(dom); DOM.to_csv(f'{O}/robust_domain.csv', index=False)
out['domain_summary'] = {'exposure_r2_range': [float(DOM.exposure_r2.min()), float(DOM.exposure_r2.max())], 'rho_eae_peer_range': [float(DOM.rho_eae_peer.min()), float(DOM.rho_eae_peer.max())],
                         'rho_followers_raw_range': [float(DOM.rho_followers_raw.min()), float(DOM.rho_followers_raw.max())]}
# 4) mixed model (random intercept for group) vs fixed effects, raw engagement with exposure controls
VIS = ['human', 'illus', 'logo', 'smile_h', 'professional_h', 'group_h', 'face_closeup_h', 'brightness', 'colorfulness', 'has_banner']
TXT = ['has_bio', 'log_bio_len', 'bio_emoji_any', 'bio_link', 'bio_cred', 'bio_sent', 'name_emoji']
BEH = ['log_ppd', 'log_posts_total', 'reply_share', 'repost_share', 'img_share', 'link_share', 'q_share', 'hashtag_share', 'log_text_len', 'post_sent', 'post_sent_miss', 'en_share']
M = S.dropna(subset=['eng_mean_log'] + VIS + TXT + BEH + ['log_follows', 'log_age']).copy()
cont = VIS[3:] + ['log_bio_len', 'bio_sent'] + BEH
for c in cont: M[c] = (M[c] - M[c].mean()) / M[c].std()
M['y'] = (M.eng_mean_log - M.eng_mean_log.mean()) / M.eng_mean_log.std()
f = "y ~ cr(log_followers, df=4, constraints='center') + log_follows + log_age + verified + " + ' + '.join(VIS + TXT + BEH)
fe = smf.ols(f + ' + C(group_id)', data=M).fit(cov_type='cluster', cov_kwds={'groups': M.group_id.astype('category').cat.codes})
me = smf.mixedlm(f, data=M, groups=M.group_id).fit(method='lbfgs')
key = ['human', 'smile_h', 'professional_h', 'img_share', 'reply_share', 'repost_share', 'q_share', 'log_posts_total']
out['mixed_vs_fe'] = {k: {'fe_b': float(fe.params[k]), 'me_b': float(me.params[k]), 'me_p': float(me.pvalues[k])} for k in key}
out['mixed_group_var_share'] = float(me.cov_re.iloc[0, 0] / (me.cov_re.iloc[0, 0] + me.scale))
# 5) nonlinear model (gradient boosting) vs ridge, grouped CV, predicting EAE from self-presentation features
X = M[VIS + TXT + BEH].values; y = M.eae.values; grp = M.group_id.values
def cvr2(model):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(X, y, grp): pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return float(r2_score(y, pred))
out['eae_from_selfpres_cv_r2'] = {'ridge': cvr2(RidgeCV(alphas=np.logspace(-3, 3, 13))), 'gradient_boosting': cvr2(HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=1))}
Xv = M[VIS].values
def cvr2X(Xm, model):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(Xm, y, grp): pred[te] = model.fit(Xm[tr], y[tr]).predict(Xm[te])
    return float(r2_score(y, pred))
out['eae_from_visual_only_cv_r2'] = {'ridge': cvr2X(Xv, RidgeCV(alphas=np.logspace(-3, 3, 13))), 'gradient_boosting': cvr2X(Xv, HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=1))}
# 6) bulk-follow check
out['bulk'] = {'edges': int(len(E)), 'bulk_share': float(E.bulk.mean()),
               'rho_peer_all_vs_nobulk': float(spearmanr(S.peer_indeg_share, S.peer_indeg_share_nobulk, nan_policy='omit')[0]),
               'rho_nobulk_followers': boot_rho(S.peer_indeg_share_nobulk, S.log_followers), 'rho_nobulk_eae': boot_rho(S.peer_indeg_share_nobulk, S.eae),
               'median_peer_share_all': float(S.peer_indeg_share.median()), 'median_peer_share_nobulk': float(S.peer_indeg_share_nobulk.median())}
T = S.dropna(subset=['eng_mean_log_t1', 'eng_mean_log_t2', 'peer_indeg_share_nobulk']).copy()
T['a'], _ = resid('eng_mean_log_t1', T); T['b'], _ = resid('eng_mean_log_t2', T)
T['pnb_logit'] = np.log((T.peer_indeg_share_nobulk + .01) / (1 - T.peer_indeg_share_nobulk + .01))
mi = smf.ols('b ~ a + pnb_logit + log_followers + C(group_id)', data=T).fit(cov_type='cluster', cov_kwds={'groups': T.group_id.astype('category').cat.codes})
out['bulk']['inc_nobulk_b'] = float(mi.params['pnb_logit']); out['bulk']['inc_nobulk_p'] = float(mi.pvalues['pnb_logit'])
# 7) single-membership only
sm = S[S.n_groups == 1]
out['single_membership'] = {'n': int(len(sm)), 'rho_eae_peer': float(spearmanr(sm.eae, sm.peer_indeg_share, nan_policy='omit')[0]), 'rho_followers_raw': float(spearmanr(sm.log_followers, sm.eng_mean_log)[0])}
json.dump(out, open(f'{O}/robustness_v2.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float)); print(DOM.round(2).to_string())
