import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import warnings; warnings.filterwarnings('ignore')
import json, itertools, numpy as np, pandas as pd, networkx as nx, statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
D = _os.path.join(_ROOT, 'data'); O = _os.path.join(_ROOT, 'outputs'); res = {}
U = pd.read_csv(f'{D}/users.csv')
res['n_kept_profiles'] = int(len(U))
S = U[U.n_orig >= 10].copy(); res['n_analytic'] = int(len(S)); res['n_groups'] = int(S.group_id.nunique())
S['log_followers'] = np.log1p(S.followers); S['log_follows'] = np.log1p(S.follows); S['log_posts_total'] = np.log1p(S.posts_total)
S['log_age'] = np.log(S.acct_age_days.clip(lower=1)); S['log_ppd'] = np.log1p(S.posts_per_day); S['log_bio_len'] = np.log1p(S.bio_len)
S = S.dropna(subset=['acct_age_days', 'eng_mean_log']).copy(); S['log_text_len'] = np.log1p(S.text_len); S['eng_rate_log'] = np.log(S.eng_rate + 1e-4)
S['human'] = (S.avatar_type == 'human_photo').astype(int); S['illus'] = (S.avatar_type == 'illustration').astype(int)
S['logo'] = (S.avatar_type == 'logo_text').astype(int); S['other_img'] = S.avatar_type.isin(['animal', 'scene_object']).astype(int)
for k in ['smile', 'professional', 'group', 'face_closeup']: S[f'{k}_h'] = S[f'p_{k}'].fillna(0) * S.human
S['bio_emoji_any'] = (S.bio_emoji > 0).astype(int); S['post_sent_miss'] = S.post_sent.isna().astype(int); S['post_sent'] = S.post_sent.fillna(S.post_sent.mean())
for c in ['brightness', 'colorfulness', 'saturation', 'contrast']: S[c] = S[c].fillna(S[c].mean())
S['no_avatar'] = S.avatar_type.isna().astype(int)
S['peer_logit'] = np.log((S.peer_indeg_share + .01) / (1 - S.peer_indeg_share + .01))
# within-pack follow network
E = pd.read_csv(f'{D}/follow_edges_within_pack.csv'); res['n_edges_within_pack'] = int(len(E))
G = nx.DiGraph(); G.add_nodes_from(U.did); G.add_edges_from(E[['src', 'dst']].drop_duplicates().values)
EXPO = "cr(log_followers, df=4, constraints='center') + log_follows + log_age + verified + C(group_id)"
def eae(y, data):
    m = smf.ols(f'{y} ~ {EXPO}', data=data).fit(); return m.resid, m.rsquared
S['eae'], r2e = eae('eng_mean_log', S); res['exposure_model_r2_rawengagement'] = r2e
S['eae_likes'], _ = eae('likes_mean_log', S)
fo_only = smf.ols("eng_mean_log ~ cr(log_followers, df=4, constraints='center')", data=S).fit(); res['followers_only_r2_rawengagement'] = fo_only.rsquared
grp_only = smf.ols('eng_mean_log ~ C(group_id)', data=S).fit(); res['group_only_r2_rawengagement'] = grp_only.rsquared
# ---------- descriptives
desc_vars = ['followers', 'follows', 'posts_total', 'acct_age_days', 'n_orig', 'posts_per_day', 'likes_median', 'eng_mean_log', 'eng_rate', 'peer_indeg_share', 'peer_inter_share', 'human', 'illus', 'logo', 'p_smile', 'bio_len', 'bio_cred', 'img_share', 'reply_share', 'en_share']
dsc = S[desc_vars].describe(percentiles=[.25, .5, .75]).T[['mean', 'std', '25%', '50%', '75%']]; dsc.to_csv(f'{O}/table1_descriptives.csv')
res['avatar_type_share'] = S.avatar_type.value_counts(normalize=True, dropna=False).round(4).to_dict()
res['domain_n'] = S.domain.value_counts().to_dict()
res['median_followers'] = float(S.followers.median()); res['median_n_orig'] = float(S.n_orig.median()); res['median_window_days'] = float(S.window_days.median())
res['median_likes_per_post'] = float(S.likes_median.median())
res['date_range_posts'] = [S.t_first.min(), S.t_last.max()]
# ---------- RQ1 agreement
IND = {'追蹤者數': 'log_followers', '原始互動': 'eng_mean_log', '互動率': 'eng_rate_log', '曝光校正互動': 'eae', '同儕入度': 'peer_indeg_share', '同儕互動': 'peer_inter_share'}
sub = S.dropna(subset=list(IND.values()))
rho = pd.DataFrame(index=IND, columns=IND, dtype=float)
for a, b in itertools.product(IND, IND): rho.loc[a, b] = spearmanr(sub[IND[a]], sub[IND[b]])[0]
rho.to_csv(f'{O}/rq1_spearman.csv'); res['rq1_n'] = int(len(sub))
top = {k: set(sub.loc[sub[v] >= sub[v].quantile(.9), 'did']) for k, v in IND.items()}
jac = pd.DataFrame(index=IND, columns=IND, dtype=float)
for a, b in itertools.product(IND, IND): jac.loc[a, b] = len(top[a] & top[b]) / len(top[a] | top[b])
jac.to_csv(f'{O}/rq1_top10_jaccard.csv')
# ---------- RQ2 blocks + coefficients
VIS = ['human', 'illus', 'logo', 'smile_h', 'professional_h', 'group_h', 'face_closeup_h', 'brightness', 'colorfulness', 'has_banner']
TXT = ['has_bio', 'log_bio_len', 'bio_emoji_any', 'bio_link', 'bio_cred', 'bio_sent', 'name_emoji']
BEH = ['log_ppd', 'log_posts_total', 'reply_share', 'repost_share', 'img_share', 'link_share', 'q_share', 'hashtag_share', 'log_text_len', 'post_sent', 'post_sent_miss', 'en_share']
EXP = ["cr(log_followers, df=4, constraints='center')", 'log_follows', 'log_age', 'verified']
BLOCKS = {'曝光': EXP, '群組': ['C(group_id)'], '視覺': VIS, '文字': TXT, '行為': BEH}
OUTS = {'追蹤者數': ('log_followers', ['群組', '視覺', '文字', '行為']), '原始互動': ('eng_mean_log', list(BLOCKS)),
        '同儕入度': ('peer_logit', list(BLOCKS))}
R = S.dropna(subset=['peer_logit', 'eng_mean_log', 'eae'] + VIS + TXT + BEH + ['log_followers', 'log_follows', 'log_age', 'verified']).copy(); res['rq2_n'] = int(len(R))
zc = VIS[3:] + TXT[1:2] + ['bio_sent'] + BEH  # continuous to standardize
for c in set(zc): R[c] = (R[c] - R[c].mean()) / R[c].std()
def r2(y, blocks):
    terms = sum((BLOCKS[b] for b in blocks), []) or ['1']
    return smf.ols(f'{y} ~ ' + ' + '.join(terms), data=R).fit().rsquared
shap_rows = []
for name, (y, bl) in OUTS.items():
    cache = {}
    for k in range(len(bl) + 1):
        for comb in itertools.combinations(bl, k): cache[frozenset(comb)] = r2(y, comb) if comb else 0.0
    full = cache[frozenset(bl)]; n = len(bl)
    from math import factorial
    for b in bl:
        phi = 0
        for k in range(n):
            for comb in itertools.combinations([x for x in bl if x != b], k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                phi += w * (cache[frozenset(comb) | {b}] - cache[frozenset(comb)])
        shap_rows.append({'outcome': name, 'block': b, 'r2_share': phi, 'r2_full': full})
SH = pd.DataFrame(shap_rows); SH.to_csv(f'{O}/rq2_r2_decomposition.csv')
# EAE is residualised on exposure+group, so decompose its R2 over self-presentation blocks only
cache = {}
blE = ['視覺', '文字', '行為']
for k in range(4):
    for comb in itertools.combinations(blE, k): cache[frozenset(comb)] = r2('eae', comb) if comb else 0.0
for b in blE:
    phi = 0
    from math import factorial
    for k in range(3):
        for comb in itertools.combinations([x for x in blE if x != b], k):
            phi += factorial(k) * factorial(3 - k - 1) / factorial(3) * (cache[frozenset(comb) | {b}] - cache[frozenset(comb)])
    shap_rows.append({'outcome': '曝光校正互動', 'block': b, 'r2_share': phi, 'r2_full': cache[frozenset(blE)]})
SH = pd.DataFrame(shap_rows); SH.to_csv(f'{O}/rq2_r2_decomposition.csv')
# standardized coefficients (outcomes z-scored), group FE, cluster-robust by group
for y in ['log_followers', 'eng_mean_log', 'eae', 'peer_logit']: R[y + '_z'] = (R[y] - R[y].mean()) / R[y].std()
spec = ' + '.join(VIS + TXT + BEH)
coef = []
for name, y, ctrl in [('追蹤者數', 'log_followers_z', 'C(group_id)'), ('原始互動（未控制曝光）', 'eng_mean_log_z', 'C(group_id)'),
                      ('曝光校正互動', 'eae_z', 'C(group_id)'), ('同儕入度（控制曝光）', 'peer_logit_z', ' + '.join(EXP) + ' + C(group_id)')]:
    m = smf.ols(f'{y} ~ {spec} + {ctrl}', data=R).fit(cov_type='cluster', cov_kwds={'groups': R.group_id.astype('category').cat.codes})
    for v in VIS + TXT + BEH:
        coef.append({'outcome': name, 'var': v, 'b': m.params[v], 'se': m.bse[v], 'p': m.pvalues[v], 'lo': m.conf_int().loc[v, 0], 'hi': m.conf_int().loc[v, 1]})
    res[f'r2_{name}'] = m.rsquared
CO = pd.DataFrame(coef); CO.to_csv(f'{O}/rq2_coefficients.csv', index=False)
# ---------- RQ3 temporal
T = S.dropna(subset=['eng_mean_log_t1', 'eng_mean_log_t2']).copy(); res['rq3_n'] = int(len(T))
T['eae_t1'], _ = eae('eng_mean_log_t1', T); T['eae_t2'], _ = eae('eng_mean_log_t2', T)
res['retest_raw'] = spearmanr(T.eng_mean_log_t1, T.eng_mean_log_t2)[0]; res['retest_eae'] = spearmanr(T.eae_t1, T.eae_t2)[0]
T2 = T.dropna(subset=['peer_logit', 'eae_t1', 'eae_t2'] + VIS + TXT + BEH).copy()
res['peer_vs_eae_t2'] = spearmanr(T2.peer_indeg_share, T2.eae_t2)[0]; res['followers_vs_eae_t2'] = spearmanr(T2.log_followers, T2.eae_t2)[0]
for c in set(zc): T2[c] = (T2[c] - T2[c].mean()) / T2[c].std()
T2['log_followers2'] = T2.log_followers ** 2
expoX = ['log_followers', 'log_followers2', 'log_follows', 'log_age', 'verified']
grpd = pd.get_dummies(T2.group_id, prefix='g', drop_first=True).astype(float)
def cv(target, cols):
    X = pd.concat([T2[cols].astype(float), grpd], axis=1).values; y = T2[target].values; pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(X, y, T2.group_id):
        # group dummies of the held-out groups are all zero -> model predicts at the reference level; fine for comparison
        m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    return r2_score(y, pred), spearmanr(y, pred)[0]
SP = VIS + TXT + BEH
models = {'M0 曝光': expoX, 'M1 曝光＋自我呈現': expoX + SP, 'M2 M1＋前期互動': expoX + SP + ['eng_mean_log_t1'],
          'M3 M2＋同儕入度': expoX + SP + ['eng_mean_log_t1', 'peer_logit']}
pred_rows = []
for tgt, lab in [('eng_mean_log_t2', '後期原始互動'), ('eae_t2', '後期曝光校正互動')]:
    for mn, cols in models.items():
        if tgt == 'eae_t2' and 'eng_mean_log_t1' in cols: cols = [c if c != 'eng_mean_log_t1' else 'eae_t1' for c in cols]
        r2v, rho_v = cv(tgt, cols); pred_rows.append({'target': lab, 'model': mn, 'cv_r2': r2v, 'cv_rho': rho_v})
PR = pd.DataFrame(pred_rows); PR.to_csv(f'{O}/rq3_out_of_time.csv', index=False)
# incremental validity: does peer attribution predict later EAE beyond earlier EAE? (OLS, cluster SE)
m_inc = smf.ols('eae_t2 ~ eae_t1 + peer_logit + log_followers + C(group_id)', data=T2).fit(cov_type='cluster', cov_kwds={'groups': T2.group_id.astype('category').cat.codes})
res['inc_peer_b'] = m_inc.params['peer_logit']; res['inc_peer_p'] = m_inc.pvalues['peer_logit']; res['inc_followers_b'] = m_inc.params['log_followers']; res['inc_followers_p'] = m_inc.pvalues['log_followers']
res['inc_eae_t1_b'] = m_inc.params['eae_t1']
# ---------- group level
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()) if x.sum() > 0 else np.nan
gl = []
mem = pd.DataFrame(json.load(open(f'{D}/raw/memberships.json'))); mem = mem[mem.did.isin(S.did)]
for g, dd in mem.groupby('group_id'):
    members = set(dd.did); sg = G.subgraph(members); n = len(members)
    if n < 20: continue
    indeg = np.array([d for _, d in sg.in_degree()])
    gl.append({'group_id': g, 'domain': S.loc[S.group_id == g, 'domain'].iloc[0] if (S.group_id == g).any() else None, 'n': n,
               'density': nx.density(sg), 'indeg_centralization': (indeg.max() - indeg).sum() / ((n - 1) * (n - 1)) if n > 1 else np.nan,
               'gini_followers': gini(S.loc[S.did.isin(members), 'followers']), 'gini_eng': gini(np.expm1(S.loc[S.did.isin(members), 'eng_mean_log'])),
               'rho_followers_peer': spearmanr(S.loc[S.did.isin(members), 'followers'], S.loc[S.did.isin(members), 'peer_indeg_share'], nan_policy='omit')[0]})
GL = pd.DataFrame(gl); GL.to_csv(f'{O}/group_level.csv', index=False)
res['n_groups_level'] = int(len(GL)); res['group_density_median'] = float(GL.density.median())
res['corr_centralization_gini_eng'] = spearmanr(GL.indeg_centralization, GL.gini_eng)[0]
res['corr_centralization_gini_eng_p'] = spearmanr(GL.indeg_centralization, GL.gini_eng)[1]
res['rho_followers_peer_within_group_median'] = float(GL.rho_followers_peer.median())
S.to_csv(f'{D}/analytic.csv', index=False)
json.dump(res, open(f'{O}/results.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
print(rho.round(2)); print(SH.round(3)); print(PR.round(3))
# ---------- robustness
rob = {}
rob['eae_vs_eae_likes'] = spearmanr(S.eae, S.eae_likes)[0]
def core(df, tag):
    df = df.copy(); df['eae_r'], _ = eae('eng_mean_log', df)
    out = {'n': int(len(df)), 'rho_followers_raw': spearmanr(df.log_followers, df.eng_mean_log)[0],
           'rho_eae_peer': spearmanr(df.eae_r, df.peer_indeg_share, nan_policy='omit')[0], 'rho_raw_peer': spearmanr(df.eng_mean_log, df.peer_indeg_share, nan_policy='omit')[0],
           'rho_followers_peer': spearmanr(df.log_followers, df.peer_indeg_share, nan_policy='omit')[0]}
    t = df.dropna(subset=['eng_mean_log_t1', 'eng_mean_log_t2']).copy(); t['a'], _ = eae('eng_mean_log_t1', t); t['b'], _ = eae('eng_mean_log_t2', t)
    out['retest_eae'] = spearmanr(t.a, t.b)[0]; out['retest_raw'] = spearmanr(t.eng_mean_log_t1, t.eng_mean_log_t2)[0]
    rob[tag] = out
core(S, 'main'); core(S[S.n_orig >= 20], 'min20posts'); core(S[S.avatar_type.isin(['human_photo', 'illustration'])], 'individual_avatars'); core(S[S.verified == 0], 'non_verified')
json.dump(rob, open(f'{O}/robustness.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(rob, ensure_ascii=False, indent=1, default=float))
