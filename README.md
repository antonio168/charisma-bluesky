# Digital charisma on Bluesky: data and code

Replication package for the manuscript "Beyond Popularity Proxies: Exposure-Adjusted Engagement and Peer Attribution as Measures of Digital Charisma on Bluesky" (submitted to *IEEE Transactions on Computational Social Systems*).

## Data source

- Public Bluesky API (`public.api.bsky.app`), accessed without authentication on 2026-12-02/03 (UTC).
- Sample: 36 starter packs, 3 in each of 12 domains (`data_public/starter_packs.csv`). The analytic sample has 2,795 accounts and 175,434 original posts.
- Accounts with the `!no-unauthenticated` label (do not show to logged-out users) were excluded before analysis.
- No face recognition, face embeddings, or attractiveness scores were computed. Avatars were downloaded only for zero-shot CLIP classification and are not distributed.

## Repository contents

| Folder | Contents |
| --- | --- |
| `data_public/` | Deidentified account-level variables (`users_analytic_deid.csv`), the within-group follow network (`follow_edges_within_group_deid.csv`), group-level statistics, and the starter-pack list |
| `code/` | Collection, feature extraction, dataset construction, analysis, robustness, figure, and wave-2 scripts |
| `outputs/` | Result tables and JSON files reported in the manuscript (`results.json`, `robustness.json`, `robustness_v2.json`, and the `rq*.csv` and `robust_domain.csv` files) |
| `figures/` | Figures produced by `code/figures.py` |

### Deidentification

- Account identifiers (DIDs) and handles are not included. Each account is represented by a 16-character salted hash (`uid` in the user file; `src` and `dst` in the edge file). The two files share the same hash, so they can be linked. The salt is not published.
- Profile text, post text, avatars, and banners are not included.
- The AT URIs of the starter packs are not included because they contain the pack creators' account identifiers. Packs are listed by name, and 35 of the 36 can be found by name with `app.bsky.graph.searchStarterPacks`. Pack G36 ("Apple Developers I") has a private-use symbol in its name and cannot be found by name search. `code/add_pack.py` reads its URI from the environment variable `G36_STARTER_PACK_URI`. The URI is available from the author on request.
- Note: the user file keeps exact follower, follow, and post counts, account age, and group membership. These are needed to reproduce the results, but they are public profile attributes, so in combination they could be matched against the live platform. Do not attempt to re-identify accounts.

## Pipeline

All paths are relative to the repository root, so the scripts can run from any location. Scripts write raw collection files to `data/` and results to `outputs/`, and create these folders when needed. `data/` holds account-level raw data and is excluded by `.gitignore`.

1. `select_packs.py` → `collect.py` (members, profiles, feeds) → `add_pack.py` (G36) → `relations2.py` (within-pack follows with record URIs; the TID gives the follow creation time) → `avatars.py`
2. `clip_avatars.py` → `clip_rescore.py` → `clip_add.py` (CLIP ViT-B/32 zero-shot avatar features)
3. `build.py` (account-level variables, peer attribution, bulk-follow flags) → `analysis.py` (RQ1–RQ3, group level) → `robust2.py` (confidence intervals, alternative EAE definitions, domains, mixed and nonlinear models, bulk follows) → `figures.py`
4. Wave 2 (not used in the submitted manuscript): `wave2.py collect` → `wave2.py analyze`

Steps 1–3 work on raw collection data containing account identifiers, which are not distributed. Re-running them means collecting the data again through the public API. Because accounts change over time, a new collection will not reproduce the exact numbers. The deidentified files in `data_public/` contain every variable used in the models, including `eae`, `peer_indeg_share`, `peer_indeg_share_nobulk`, and the CLIP probabilities. They can be used to check the RQ1–RQ3 models and the robustness checks without re-collection. `analysis.py` and `robust2.py` read `data/users.csv` / `data/analytic.csv` and identify accounts by a `did` column. To run them on the public files, copy them to those locations and rename `uid` to `did`. The group-level section of `analysis.py` also reads `data/raw/memberships.json`, which is not distributed; `group_level.csv` holds its output.

Environment: Python 3.13 with pandas, numpy, scipy, statsmodels, scikit-learn, networkx, torch, open_clip_torch, Pillow, vaderSentiment, requests, and matplotlib (see `requirements.txt`). The original collection and analysis ran in a Linux cloud sandbox provided by Claude (Anthropic), where the scripts used absolute paths. In this public version those paths have been replaced with paths relative to the repository root. No other change was made to the analysis logic.

## Main variables

- `log_followers`: log(1 + followers)
- `eng_mean_log`: mean over original posts of log(1 + likes + reposts + replies + quotes), i.e., raw engagement
- `eae`: exposure-adjusted engagement, the residual of raw engagement on the exposure model (manuscript, Eq. 1)
- `peer_indeg_share`: share of same-pack members, excluding the pack creator, who follow the account. `peer_indeg_share_nobulk` excludes bulk follows.
- `peer_inter_share`: share of same-pack members who replied to or reposted the account's posts
- `avatar_type`, `p_smile`, `p_professional`, …: CLIP zero-shot avatar features
- `*_t1`, `*_t2`: early and late halves of each account's original posts
- Edge file `bulk`: 1 if the same account followed 10 or more members of the same pack within 60 seconds

## Ethics

The study uses only publicly available data that can be accessed without login. It respects opt-out labels and involves no interaction with users.
