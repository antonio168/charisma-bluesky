"""Build user-level dataset from raw Bluesky collection + avatar features."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, os, re, glob, numpy as np, pandas as pd
from datetime import datetime, timezone, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
R = _os.path.join(_ROOT, 'data/raw'); D = _os.path.join(_ROOT, 'data')
COLLECTED = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
SETTLE = timedelta(hours=48)
packs = json.load(open(f'{R}/packs.json')); mem = json.load(open(f'{R}/memberships.json'))
prof = json.load(open(f'{R}/profiles.json')); keep = json.load(open(f'{R}/kept_dids.json')); keepset = set(keep)
pack_by = {p['group_id']: p for p in packs}
for p in packs: p['creator_did'] = p['uri'].split('/')[2]
vader = SentimentIntensityAnalyzer()
EMOJI = re.compile('[\U0001F300-\U0001FAFF☀-➿]')
URL = re.compile(r'https?://|www\.|\b\w+\.(com|org|net|io|dev|app|social|me|co|uk)\b', re.I)
CRED = re.compile(r'\b(ph\.?d|dr\.|professor|prof\.|phd|md|editor|reporter|journalist|author|writer|founder|ceo|director|scientist|researcher|award|bestselling|lecturer|engineer|developer|composer|chef|photographer|illustrator|artist|teacher|coach|broadcaster)\b', re.I)
def parse(ts):
    try: return datetime.fromisoformat(ts.replace('Z', '+00:00'))
    except Exception: return None
def did_of(uri): return uri.split('/')[2] if uri and uri.startswith('at://') else None
rows, inter_edges = [], []
for did in keep:
    pr = prof[did]; fn = f'{R}/feeds/{did.replace(":", "_")}.json'
    if not os.path.exists(fn): continue
    feed = json.load(open(fn))
    orig, reps, rts = [], [], []
    for it in feed:
        if it.get('repost_by') == did:
            rts.append(it); tgt = it['author']
            if tgt in keepset and tgt != did: inter_edges.append((did, tgt, 'repost'))
        elif it['author'] == did and it.get('reply_parent'):
            reps.append(it); tgt = did_of(it['reply_parent'])
            if tgt in keepset and tgt != did: inter_edges.append((did, tgt, 'reply'))
        elif it['author'] == did:
            orig.append(it)
    # keep posts created after account creation and within 1 year of collection
    for o in orig: o['t'] = parse(o.get('createdAt') or '')
    created0 = parse(pr.get('createdAt') or '')
    n_raw = len(orig)
    orig = [o for o in orig if o['t'] and o['t'] <= COLLECTED - SETTLE and (created0 is None or o['t'] >= created0 - timedelta(days=1))]
    orig.sort(key=lambda o: o['t'])
    times = [parse(x.get('createdAt') or '') for x in feed if x.get('author') == did]
    times = [t for t in times if t and t <= COLLECTED]
    bio = pr.get('description') or ''
    r = dict(did=did, followers=pr.get('followersCount', 0), follows=pr.get('followsCount', 0), posts_total=pr.get('postsCount', 0),
             created=pr.get('createdAt'), has_avatar=int(bool(pr.get('avatar'))), has_banner=int(bool(pr.get('banner'))),
             verified=int((pr.get('verification') or {}).get('verifiedStatus') == 'valid'),
             bio_len=len(bio), has_bio=int(len(bio.strip()) > 0), bio_emoji=len(EMOJI.findall(bio)), bio_link=int(bool(URL.search(bio))),
             bio_cred=int(bool(CRED.search(bio))), bio_hashtag=bio.count('#'), bio_sent=vader.polarity_scores(bio)['compound'] if bio else 0.0,
             name_emoji=int(bool(EMOJI.search(pr.get('displayName') or ''))),
             n_orig=len(orig), n_orig_raw=n_raw, n_reply=len(reps), n_repost=len(rts))
    created = parse(pr.get('createdAt') or '')
    r['acct_age_days'] = (COLLECTED - created).days if created else np.nan
    if times:
        span = max((max(times) - min(times)).total_seconds() / 86400, 1.0)
        r['window_days'] = span; r['posts_per_day'] = (len(orig) + len(reps)) / span
        r['days_since_last'] = (COLLECTED - max(times)).total_seconds() / 86400
    tot = len(orig) + len(reps) + len(rts)
    r['reply_share'] = len(reps) / tot if tot else np.nan; r['repost_share'] = len(rts) / tot if tot else np.nan
    if orig:
        L = np.array([o['likes'] for o in orig]); RP = np.array([o['reposts'] for o in orig]); RE = np.array([o['replies'] for o in orig]); Q = np.array([o['quotes'] for o in orig])
        r['likes_mean_log'] = float(np.mean(np.log1p(L))); r['likes_median'] = float(np.median(L))
        r['eng_mean_log'] = float(np.mean(np.log1p(L + RP + RE + Q)))
        r['eng_rate'] = float(np.mean((L + RP + RE + Q) / max(r['followers'], 1)))
        EN = L + RP + RE + Q; lg = np.log1p(EN)
        r['eng_median_log'] = float(np.median(lg))
        cap = np.quantile(EN, .95); r['eng_trim_log'] = float(np.mean(np.log1p(np.minimum(EN, cap))))
        rec = [o for o in orig if o['t'] >= COLLECTED - SETTLE - timedelta(days=90)]
        r['n_orig_90'] = len(rec)
        if len(rec) >= 5: r['eng_mean_log_90'] = float(np.mean([np.log1p(o['likes'] + o['reposts'] + o['replies'] + o['quotes']) for o in rec]))
        hrs = [o['t'].hour for o in orig]; r['post_hour_mean_sin'] = float(np.mean(np.sin(np.array(hrs) * np.pi / 12))); r['post_hour_mean_cos'] = float(np.mean(np.cos(np.array(hrs) * np.pi / 12)))
        txt = [o['text'] or '' for o in orig]
        r['img_share'] = float(np.mean([o['n_img'] > 0 or (o['embed'] or '').endswith(('images', 'video', 'recordWithMedia')) for o in orig]))
        r['link_share'] = float(np.mean([(o['embed'] or '').endswith('external') or bool(URL.search(t)) for o, t in zip(orig, txt)]))
        r['q_share'] = float(np.mean(['?' in t for t in txt])); r['hashtag_share'] = float(np.mean(['#' in t for t in txt]))
        r['text_len'] = float(np.mean([len(t) for t in txt]))
        en = [t for o, t in zip(orig, txt) if (o.get('langs') or ['en'])[0].startswith('en') and t]
        r['en_share'] = len(en) / len(orig); r['post_sent'] = float(np.mean([vader.polarity_scores(t)['compound'] for t in en])) if en else np.nan
        # temporal halves
        h = len(orig) // 2
        if h >= 5:
            for tag, part in (('t1', orig[:h]), ('t2', orig[h:])):
                LL = np.array([o['likes'] for o in part]); EE = np.array([o['likes'] + o['reposts'] + o['replies'] + o['quotes'] for o in part])
                r[f'likes_mean_log_{tag}'] = float(np.mean(np.log1p(LL))); r[f'eng_mean_log_{tag}'] = float(np.mean(np.log1p(EE)))
                r[f'img_share_{tag}'] = float(np.mean([o['n_img'] > 0 for o in part]))
            r['t_split'] = orig[h]['t'].isoformat(); r['t_first'] = orig[0]['t'].isoformat(); r['t_last'] = orig[-1]['t'].isoformat()
    rows.append(r)
U = pd.DataFrame(rows)
# memberships -> group (primary = first listed pack in pack order); multi-membership flag
m = pd.DataFrame(mem); m = m[m.did.isin(U.did)]
order = {p['group_id']: i for i, p in enumerate(packs)}
m['o'] = m.group_id.map(order); m = m.sort_values('o')
U['n_groups'] = U.did.map(m.groupby('did').size())
U['group_id'] = U.did.map(m.drop_duplicates('did').set_index('did').group_id)
U['domain'] = U.group_id.map(lambda g: pack_by[g]['domain'])
# within-pack follow network (complete, getRelationships) with follow-record timestamps (TID)
TIDA = '234567abcdefghijklmnopqrstuvwxyz'
def tid_time(uri):
    k = uri.rsplit('/', 1)[-1]; v = 0
    for ch in k: v = v * 32 + TIDA.index(ch)
    return (v >> 10) / 1e6
E = []
for f in glob.glob(f'{R}/relations2/*.json'):
    d = json.load(open(f)); E += [(s_, t_, d['g'], u_) for s_, t_, u_ in d['edges']]
E = pd.DataFrame(E, columns=['src', 'dst', 'g', 'uri']).drop_duplicates(['src', 'dst', 'g'])
E['t'] = E.uri.map(tid_time)
# bulk = the follower created >= 10 follows to members of the same pack within a 60-second window around this follow
E = E.sort_values(['g', 'src', 't']).reset_index(drop=True); bulk = np.zeros(len(E), bool)
for (g_, s_), idx in E.groupby(['g', 'src']).groups.items():
    tt = E.loc[idx, 't'].values; ii = np.array(idx)
    lo = np.searchsorted(tt, tt - 30, 'left'); hi = np.searchsorted(tt, tt + 30, 'right')
    bulk[ii[(hi - lo) >= 10]] = True
E['bulk'] = bulk
E.drop(columns=['uri']).to_csv(f'{D}/follow_edges_within_pack.csv', index=False)
pd.DataFrame(inter_edges, columns=['src', 'dst', 'kind']).to_csv(f'{D}/interaction_edges.csv', index=False)
# peer attribution: share of same-pack members (excluding pack creator) who follow the user
members = m.groupby('group_id').did.apply(set).to_dict()
creators = {p['group_id']: p['creator_did'] for p in packs}
followers_of = E.groupby(['g', 'dst']).src.apply(set).to_dict(); followers_nb = E[~E.bulk].groupby(['g', 'dst']).src.apply(set).to_dict()
IE = pd.DataFrame(inter_edges, columns=['src', 'dst', 'kind'])
inter_from = IE.groupby('dst').src.apply(set).to_dict()
pa, pi, pa_n, pnb = {}, {}, {}, {}
for _, row in m.iterrows():
    g, u = row.group_id, row.did
    peers = members[g] - {u, creators[g]}
    if len(peers) < 10: continue
    fol = followers_of.get((g, u), set()) & peers; it = inter_from.get(u, set()) & peers
    pnb.setdefault(u, []).append(len(followers_nb.get((g, u), set()) & peers) / len(peers))
    pa.setdefault(u, []).append(len(fol) / len(peers)); pi.setdefault(u, []).append(len(it) / len(peers)); pa_n.setdefault(u, []).append(len(fol))
U['peer_indeg_share'] = U.did.map(lambda u: np.mean(pa[u]) if u in pa else np.nan)
U['peer_indeg_share_nobulk'] = U.did.map(lambda u: np.mean(pnb[u]) if u in pnb else np.nan)
U['peer_indeg_n'] = U.did.map(lambda u: np.mean(pa_n[u]) if u in pa_n else np.nan)
U['peer_inter_share'] = U.did.map(lambda u: np.mean(pi[u]) if u in pi else np.nan)
# avatar features
A = pd.read_csv(f'{D}/avatar_features.csv')
U = U.merge(A, on='did', how='left')
U.to_csv(f'{D}/users.csv', index=False)
print(U.shape, 'edges', len(E), 'inter edges', len(IE))
print(U[['followers', 'n_orig', 'peer_indeg_share', 'p_human_photo']].describe().T)
