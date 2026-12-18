import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import torch, open_clip, numpy as np, pandas as pd
model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); tok = open_clip.get_tokenizer('ViT-B-32'); model.eval()
A = pd.read_csv(_os.path.join(_ROOT, 'data/avatar_features.csv')); E = torch.tensor(np.load(_os.path.join(_ROOT, 'data/avatar_clip_emb.npy')).astype(np.float32))
assert len(A) == len(E)
CLS = {'human_photo': ['a photograph of a real person', 'a selfie photo of a real person', 'a portrait photograph of a man or a woman', 'a photograph of people'],
       'illustration': ['a cartoon drawing', 'an illustrated cartoon character', 'an anime drawing', 'a digital painting or artwork', 'a cartoon drawing of a person', 'a cartoon animal mascot'],
       'logo_text': ['a logo', 'an icon with text', 'a text graphic', 'a badge or emblem'],
       'animal': ['a photograph of a real animal', 'a photo of a pet dog or cat', 'a photograph of a bird'],
       'scene_object': ['a photograph of a landscape', 'a photograph of an object', 'a photograph of a building or place']}
with torch.no_grad():
    T = []
    for k, ps in CLS.items():
        t = model.encode_text(tok(ps)); t = t / t.norm(dim=-1, keepdim=True); t = t.mean(0); T.append(t / t.norm())
    T = torch.stack(T); P = (100 * E @ T.T).softmax(-1).numpy()
for i, k in enumerate(CLS): A[f'p_{k}'] = P[:, i]
A['avatar_type'] = np.array(list(CLS))[P.argmax(1)]
A.to_csv(_os.path.join(_ROOT, 'data/avatar_features.csv'), index=False)
print(A.avatar_type.value_counts(normalize=True).round(3))
s = A.sample(48, random_state=7).reset_index(drop=True); print(' '.join(f'{i}:{t[:5]}' for i, t in enumerate(s.avatar_type)))
s2 = A.sample(48, random_state=11).reset_index(drop=True); s2[['did', 'avatar_type', 'p_smile', 'p_professional']].to_csv(_os.path.join(_ROOT, 'outputs/clip_check_sample2.csv'))
