import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
O = _os.path.join(_ROOT, 'outputs'); F = f'{O}/figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 300})
EN = {'追蹤者數': 'Followers', '原始互動': 'Raw engagement', '互動率': 'Engagement rate', '曝光校正互動': 'Exposure-adjusted engagement (EAE)', '同儕入度': 'Peer in-degree', '同儕互動': 'Peer interaction',
      '曝光': 'Exposure', '群組': 'Group', '視覺': 'Visual (avatar)', '文字': 'Text (bio)', '行為': 'Posting behaviour'}
# Fig 2 correlation heatmap
rho = pd.read_csv(f'{O}/rq1_spearman.csv', index_col=0); lab = [EN[x] for x in rho.index]
fig, ax = plt.subplots(figsize=(6.4, 5.2)); m = rho.values
im = ax.imshow(m, cmap='RdBu_r', vmin=-1, vmax=1)
for i in range(len(m)):
    for j in range(len(m)):
        ax.text(j, i, f'{m[i, j]:.2f}', ha='center', va='center', fontsize=8.5, color='white' if abs(m[i, j]) > .6 else 'black')
ax.set_xticks(range(len(m)), lab, rotation=35, ha='right'); ax.set_yticks(range(len(m)), lab)
fig.suptitle('Figure 2. Spearman correlations among indicators', x=.02, ha='left', fontsize=10.5)
fig.colorbar(im, ax=ax, shrink=.75); fig.tight_layout(); fig.savefig(f'{F}/fig2_indicator_correlations.png'); plt.close()
# Fig 3 R2 decomposition
SH = pd.read_csv(f'{O}/rq2_r2_decomposition.csv'); order = ['追蹤者數', '原始互動', '曝光校正互動', '同儕入度']; blocks = ['曝光', '群組', '行為', '視覺', '文字']
col = {'曝光': '#2F6DB5', '群組': '#9DB9DE', '行為': '#555555', '視覺': '#A0A0A0', '文字': '#D0D0D0'}
fig, ax = plt.subplots(figsize=(7.4, 3.8)); left = np.zeros(len(order))
for b in blocks:
    v = np.array([SH[(SH.outcome == o) & (SH.block == b)].r2_share.sum() for o in order])
    ax.barh(range(len(order)), v, left=left, color=col[b], label=EN[b], edgecolor='white', height=.6); left += v
for i, o in enumerate(order): ax.text(left[i] + .01, i, f'R² = {left[i]:.2f}', va='center', fontsize=9)
ax.set_yticks(range(len(order)), [EN[o] for o in order]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel('Share of variance explained (Shapley decomposition of R²)')
ax.legend(ncol=3, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(.4, -.25)); ax.set_title('Figure 3. What explains each indicator', loc='left', fontsize=10.5)
fig.tight_layout(); fig.savefig(f'{F}/fig3_r2_decomposition.png'); plt.close()
# Fig 4 out-of-time
PR = pd.read_csv(f'{O}/rq3_out_of_time.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
for ax, t, ttl in zip(axs, ['後期原始互動', '後期曝光校正互動'], ['Later raw engagement', 'Later EAE']):
    d = PR[PR.target == t]; ax.barh(range(len(d)), d.cv_r2, color=['#A0A0A0', '#A0A0A0', '#2F6DB5', '#A0A0A0'], height=.6)
    for i, v in enumerate(d.cv_r2): ax.text(max(v, 0) + .01, i, f'{v:.2f}', va='center', fontsize=9)
    ax.set_title(ttl, fontsize=10); ax.set_xlim(min(0, d.cv_r2.min()) - .02, 1.05); ax.set_xlabel('Grouped 5-fold CV R²')
axs[0].set_yticks(range(4), ['M0 Exposure', 'M1 + Self-presentation', 'M2 + Earlier engagement', 'M3 + Peer in-degree']); axs[0].invert_yaxis()
fig.suptitle('Figure 4. Out-of-time prediction (groups unseen in training)', x=.02, ha='left', fontsize=10.5); fig.tight_layout(); fig.savefig(f'{F}/fig4_out_of_time.png'); plt.close()
print('figures done')
