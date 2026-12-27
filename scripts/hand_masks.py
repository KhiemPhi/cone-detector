"""Hand masks for the training frames of the instruments, without a hand label and without a hand model (the public hand model finds
no gloved hand). Per video:
  1. the backbone as it starts (ImageNet) says which cells are SPECIFIC to a recording: cells with no good match in the other recordings
     of the video. These turn out to be the hand and its grip, not the instrument.
  2. a colour model (Lab, saturation, value; logistic) is fitted: pixels of the most specific cells against pixels of the least specific
  3. every frame gets the pixels the colour model calls hand; a mask is kept only if it is one compact region of plausible size
     (if the video's own model fails on a frame, the models of the other videos are tried)
Saved: data/hand_masks/<name>.npz with one 160 x 160 mask (uint8, of the letterboxed 640 x 640 frame) per training image; frames without
a trustworthy mask are left out.
python scripts/hand_masks.py data/yolo_protocols/instrument28_inc7_timesplit instrument28 inc7 instrument28_timesplit"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from ultralytics.nn.tasks import DetectionModel
from yolo.clutter import Objects, recording, rows_of, zoomed
from yolo.cone_ssl import backbone
from yolo.data import DataManager
torch.set_num_threads(12)
G, K, S, M = 14, 4, 448, 160


def colour(a):
    """uint8 RGB (..., H, W, 3) -> Lab, saturation, value and their squares"""
    shape, a = a.shape, np.ascontiguousarray(a.reshape(-1, a.shape[-2], 3))
    c = np.concatenate([cv2.cvtColor(a, cv2.COLOR_RGB2LAB), cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[..., 1:]], -1).astype(np.float32).reshape(*shape[:-1], 5) / 255
    return np.concatenate([c, c ** 2], -1)


def mask_of(model, small):
    p = cv2.GaussianBlur(model.predict_proba(colour(small).reshape(-1, 10))[:, 1].reshape(M, M).astype(np.float32), (0, 0), 1.5) > .6
    n, parts, stats, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8))
    if n < 2:
        return None
    big = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    ok = .02 < p.mean() < .45 and stats[big, cv2.CC_STAT_AREA] > .7 * p.sum()
    return (parts == big) if ok else None

data = DataManager(dict(data_path=sys.argv[1], dataset=sys.argv[2], split=sys.argv[3]))
rows = rows_of(data)
frames = Objects(rows, 640)
net = DetectionModel('yolo26n.yaml', nc=1, verbose=False)
net.load(torch.load('yolo26n-cls.pt', map_location='cpu', weights_only=False))
net.eval()
conditions = {}
for i, (p, _) in enumerate(rows):
    c, r = recording(p, i)
    conditions.setdefault(c, {}).setdefault(r, []).append(i)
models = {}
for c, recs in sorted(conditions.items()):
    idx, R = [v[j] for v in recs.values() for j in np.linspace(0, len(v) - 1, K).astype(int)], len(recs)
    f, views = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 28):
            z, _ = zoomed(torch.stack([frames[i][0] for i in idx[s:s + 28]]), torch.stack([frames[i][1] for i in idx[s:s + 28]]), S, margin=1.4)
            maps = backbone(net, z)
            f.append(torch.cat([F.normalize(F.adaptive_avg_pool2d(maps[L].float(), G), dim=1) for L in (6, 8)], 1).flatten(2).transpose(1, 2))
            views.append(z)
    f, views = torch.cat(f), torch.cat(views)
    f = F.normalize(f - f.mean((0, 1)), dim=2).view(R, K * G * G, -1)
    specific = []
    for k in range(K):
        best = torch.stack([(f[:, k * G * G:(k + 1) * G * G] @ f[j].T).amax(2) for j in range(R)], 1)
        best[torch.arange(R), torch.arange(R)] = float('nan')
        specific.append(1 - best.nanmean(1))
    specific = torch.stack(specific, 1).flatten(0, 1)
    cells = F.interpolate(specific.view(-1, 1, G, G), size=S, mode='nearest')[:, 0].numpy()
    col = colour((views.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8))
    rng, pos, neg = np.random.default_rng(0), col[cells >= np.quantile(cells, .85)], col[cells <= np.quantile(cells, .5)]
    X = np.concatenate([pos[rng.choice(len(pos), 20000)], neg[rng.choice(len(neg), 20000)]])
    models[c] = LogisticRegression(max_iter=300).fit(X, np.r_[np.ones(20000), np.zeros(20000)])
    print(c, f'{R} recordings; colour model fitted', flush=True)
out, seen = {}, {}
for c, recs in sorted(conditions.items()):
    kept = other = total = 0
    for i in sorted({i for v in recs.values() for i in v}):
        path = rows[i][0]
        if path in seen:
            continue
        seen[path] = True
        total += 1
        small = cv2.resize((frames[i][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8), (M, M), interpolation=cv2.INTER_AREA)
        for name in [c] + [n for n in models if n != c]:
            m = mask_of(models[name], small)
            if m is not None:
                out[os.path.basename(path)] = m.astype(np.uint8)
                kept += 1
                other += name != c
                break
    print(c, f'{kept} of {total} frames with a hand mask ({other} from another video\'s colour model)', flush=True)
os.makedirs('data/hand_masks', exist_ok=True)
held = {}                                                     # test frames: the same colour models (the video of a frame is in its name)
for path, boxes in data.test:
    c = recording(path)[0]
    small = cv2.resize((Objects([(path, tuple(boxes[0][1:]) if len(boxes) else (.1, .1, .9, .9))], 640)[0][0].permute(1, 2, 0).numpy() * 255).astype(np.uint8), (M, M), interpolation=cv2.INTER_AREA)
    for name in ([c] if c in models else []) + [n for n in models if n != c]:
        m = mask_of(models[name], small)
        if m is not None:
            held[os.path.basename(path)] = m.astype(np.uint8)
            break
print(f'test: {len(held)} of {len(data.test)} frames with a hand mask', flush=True)
np.savez_compressed(f'data/hand_masks/{sys.argv[4]}_test.npz', **held)
np.savez_compressed(f'data/hand_masks/{sys.argv[4]}.npz', **out)
