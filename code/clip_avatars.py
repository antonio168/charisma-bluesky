import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import os, json, torch, open_clip, numpy as np, pandas as pd
from PIL import Image, ImageStat
torch.set_num_threads(2)
A = _os.path.join(_ROOT, 'data/avatars'); OUT = _os.path.join(_ROOT, 'data/avatar_features.csv')
model, _, prep = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
tok = open_clip.get_tokenizer('ViT-B-32'); model.eval()
TYPE = {'human_photo': 'a photo of a real person',
        'illustration': 'a cartoon, anime or illustrated drawing of a character',
        'logo_text': 'a logo, icon or text graphic',
        'animal': 'a photo of an animal or pet',
        'scene_object': 'a photo of a landscape, place or object'}
PAIRS = {'smile': ('a photo of a smiling person', 'a photo of a person with a neutral, serious expression'),
         'professional': ('a professional studio headshot portrait', 'a casual snapshot of a person'),
         'group': ('a photo of a group of several people', 'a photo of a single person'),
         'face_closeup': ('a close-up photo of a face', 'a photo of a person taken from far away')}
with torch.no_grad():
    def enc(txts):
        t = model.encode_text(tok(txts)); return t / t.norm(dim=-1, keepdim=True)
    T_type = enc(list(TYPE.values())); T_pairs = {k: enc(list(v)) for k, v in PAIRS.items()}
files = sorted(f for f in os.listdir(A) if f.endswith('.jpg'))
rows, embs = [], []
def lowlevel(im):
    a = np.asarray(im.convert('RGB').resize((128, 128))).astype(float)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    rg, yb = R - G, 0.5 * (R + G) - B
    colorful = np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2)  # Hasler & Suesstrunk 2003
    hsv = np.asarray(im.convert('RGB').convert('HSV').resize((128, 128))).astype(float)
    gray = a.mean(axis=2)
    return dict(brightness=gray.mean() / 255, contrast=gray.std() / 255, saturation=hsv[..., 1].mean() / 255, colorfulness=colorful)
BS = 32
for i in range(0, len(files), BS):
    batch, ok = [], []
    for f in files[i:i+BS]:
        try:
            im = Image.open(f'{A}/{f}'); im.load(); batch.append(prep(im.convert('RGB'))); ok.append((f, lowlevel(im)))
        except Exception: pass
    if not batch: continue
    with torch.no_grad():
        e = model.encode_image(torch.stack(batch)); e = e / e.norm(dim=-1, keepdim=True)
        pt = (100 * e @ T_type.T).softmax(-1).numpy()
        pp = {k: (100 * e @ v.T).softmax(-1)[:, 0].numpy() for k, v in T_pairs.items()}
    for j, (f, ll) in enumerate(ok):
        r = {'did': f[:-4].replace('did_plc_', 'did:plc:').replace('did_web_', 'did:web:')}
        for k, p in zip(TYPE, pt[j]): r[f'p_{k}'] = float(p)
        for k in PAIRS: r[f'p_{k}'] = float(pp[k][j])
        r.update(ll); rows.append(r)
    embs.append(e.numpy().astype(np.float16))
    if i % 640 == 0: print(i, flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
np.save(_os.path.join(_ROOT, 'data/avatar_clip_emb.npy'), np.concatenate(embs))
print('done', len(rows))
