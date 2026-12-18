"""CLIP features for avatars not yet scored, using the same prompt ensembles as clip_avatars.py + clip_rescore.py."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))  # this code/ folder
_ROOT = _os.path.dirname(_HERE)  # repository root
for _d in ('data/raw', 'outputs/figures'): _os.makedirs(_os.path.join(_ROOT, _d), exist_ok=True)
import os, numpy as np, pandas as pd, torch, open_clip
from PIL import Image
import importlib.util, sys
torch.set_num_threads(2)
A = _os.path.join(_ROOT, 'data/avatars'); F = _os.path.join(_ROOT, 'data/avatar_features.csv'); EMB = _os.path.join(_ROOT, 'data/avatar_clip_emb.npy')
old = pd.read_csv(F); E0 = np.load(EMB)
spec = importlib.util.spec_from_file_location('ca', _os.path.join(_HERE, 'clip_avatars.py'))
src = open(_os.path.join(_HERE, 'clip_avatars.py')).read()
lowlevel_src = src[src.index('def lowlevel'):src.index('BS = 32')]
exec(lowlevel_src)
model, _, prep = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); tok = open_clip.get_tokenizer('ViT-B-32'); model.eval()
CLS = {'human_photo': ['a photograph of a real person', 'a selfie photo of a real person', 'a portrait photograph of a man or a woman', 'a photograph of people'],
       'illustration': ['a cartoon drawing', 'an illustrated cartoon character', 'an anime drawing', 'a digital painting or artwork', 'a cartoon drawing of a person', 'a cartoon animal mascot'],
       'logo_text': ['a logo', 'an icon with text', 'a text graphic', 'a badge or emblem'],
       'animal': ['a photograph of a real animal', 'a photo of a pet dog or cat', 'a photograph of a bird'],
       'scene_object': ['a photograph of a landscape', 'a photograph of an object', 'a photograph of a building or place']}
PAIRS = {'smile': ('a photo of a smiling person', 'a photo of a person with a neutral, serious expression'),
         'professional': ('a professional studio headshot portrait', 'a casual snapshot of a person'),
         'group': ('a photo of a group of several people', 'a photo of a single person'),
         'face_closeup': ('a close-up photo of a face', 'a photo of a person taken from far away')}
with torch.no_grad():
    def enc(t):
        e = model.encode_text(tok(t)); return e / e.norm(dim=-1, keepdim=True)
    T = []
    for k, ps in CLS.items():
        t = enc(ps).mean(0); T.append(t / t.norm())
    T = torch.stack(T); TP = {k: enc(list(v)) for k, v in PAIRS.items()}
have = set(old.did)
files = sorted(f for f in os.listdir(A) if f.endswith('.jpg') and f[:-4].replace('did_plc_', 'did:plc:').replace('did_web_', 'did:web:') not in have)
rows, embs = [], []
for f in files:
    try:
        im = Image.open(f'{A}/{f}'); im.load(); x = prep(im.convert('RGB')).unsqueeze(0)
    except Exception: continue
    with torch.no_grad():
        e = model.encode_image(x); e = e / e.norm(dim=-1, keepdim=True)
        pt = (100 * e @ T.T).softmax(-1).numpy()[0]; pp = {k: float((100 * e @ v.T).softmax(-1)[0, 0]) for k, v in TP.items()}
    r = {'did': f[:-4].replace('did_plc_', 'did:plc:').replace('did_web_', 'did:web:')}
    for k, p in zip(CLS, pt): r[f'p_{k}'] = float(p)
    for k in PAIRS: r[f'p_{k}'] = pp[k]
    r.update(lowlevel(im)); r['avatar_type'] = list(CLS)[int(pt.argmax())]
    rows.append(r); embs.append(e.numpy().astype(np.float16))
new = pd.DataFrame(rows)
pd.concat([old, new], ignore_index=True)[old.columns].to_csv(F, index=False)
np.save(EMB, np.concatenate([E0] + embs) if embs else E0)
print('added', len(new), new.avatar_type.value_counts().to_dict() if len(new) else {})
