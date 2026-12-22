"""Which closed-form map moves the cones best over a whole stream? CPU only.   python scripts/native_move_test.py <run dir> <task>
The run's detectors are kept; the cones are written and moved again from task 1 to <task> with each map, then graded on labelled
test boxes with the features of the last detector (naming accuracy per task of the classes, and their mean)."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
from ultralytics import YOLO
torch.set_num_threads(8)
from yolo import cone_native as cn
from yolo.data import DataManager

run, T = sys.argv[1], int(sys.argv[2])
args = json.load(open(run + '/results.json'))['settings']
data = DataManager(args)
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval()
file = f'{run}/move_test_task{T}.pt'


@torch.no_grad()
def feats(m, items):
    store, out = {}, []
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=4, collate_fn=lambda v: v[0]):
        m(x[None])
        out.append(torch.cat([cn.pooled(store[i], [b], store[i].shape[3] / x.shape[2]) for i in cn.LAYERS], 1))
    [h.remove() for h in hooks]
    return torch.cat(out)


if not os.path.exists(file):
    cache, previous = [], None
    for t in range(1, T + 1):
        rng = np.random.default_rng(t)
        items = [x for x in data.task_images(t - 1)[0] if x[1]]
        items = [items[i] for i in sorted(rng.choice(len(items), min(700, len(items)), replace=False))]
        boxes, labels = [], []
        for _, b in items:
            lo, size = rng.uniform(0, .7, (4, 2)), rng.uniform(.1, .3, (4, 2))
            boxes.append(np.r_[np.array([v[1:] for v in b]), np.c_[lo, lo + size]])
            labels += [v[0] for v in b] + [-1] * 4
        it, now = [(p, b) for (p, _), b in zip(items, boxes)], net(t)
        cache.append(dict(labels=np.array(labels), new=feats(now, it), old=feats(previous, it) if previous else None))
        previous = now
        print('task', t, 'collected', flush=True)
    torch.save(cache, file)
cache = torch.load(file, weights_only=False)
d = torch.load(f'{run}/diagnose_task{T}.pt', weights_only=False)
ftest, ytest, seen = d['ftest'], d['ytest'], data.seen(T - 1)


def fit(u, v, lam, identity):
    mu, mv, s = u.mean(0), v.mean(0), u.std(0).clamp(min=1e-6)
    a = (u - mu) / s
    target = v - mv - (u - mu if identity else 0)
    A = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(u.shape[1], dtype=u.dtype), a.T @ target) / s[:, None]
    if identity:
        A = A + torch.eye(len(A), dtype=A.dtype)
    return A, mv - mu @ A


def diagonal(u, v):
    mu, mv = u.mean(0), v.mean(0)
    a = ((u - mu) * (v - mv)).sum(0) / (u - mu).pow(2).sum(0).clamp(min=1e-9)
    return torch.diag(a), mv - mu * a


SIX, THREE, ONE = [128, 128, 128, 128, 256, 256], [256, 256, 512], [1024]
VARIANTS = {'stale (no move)': None, 'run: blocks, to zero .01': (SIX, .01, False)}
for lam in (.001, .1):
    VARIANTS[f'blocks, to zero {lam}'] = (SIX, lam, False)
for lam in (.01, .1, 1., 10.):
    VARIANTS[f'blocks, to identity {lam}'] = (SIX, lam, True)
VARIANTS.update({'layers, to zero .01': (THREE, .01, False), 'layers, to identity .1': (THREE, .1, True), 'layers, to identity 1': (THREE, 1., True),
                 'all, to zero .01': (ONE, .01, False), 'all, to identity 1': (ONE, 1., True), 'per channel': 'diagonal'})


def grade(m):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        k = np.isin(ytest, cl)
        if k.any():
            p = np.array(seen)[m.probabilities(ftest[k], seen)['fused'].argmax(1)]
            out.append(round(100 * float(np.mean([(p == ytest[k])[ytest[k] == c].mean() for c in cl if (ytest == c).any()])), 1))
    return out, round(float(np.mean(out)), 1)


for name, v in VARIANTS.items():
    m = cn.ConeMemory()
    for c in cache:
        new, y = c['new'].double(), c['labels']
        if c['old'] is not None and v is not None:
            old, parts, at = c['old'].double(), [], 0
            for dim in (SIX if v == 'diagonal' else v[0]):
                parts.append(diagonal(old[:, at:at + dim], new[:, at:at + dim]) if v == 'diagonal' else fit(old[:, at:at + dim], new[:, at:at + dim], v[1], v[2]))
                at += dim
            m.move(torch.block_diag(*[A for A, _ in parts]), torch.cat([b for _, b in parts]))
        m.write(c['new'][torch.from_numpy(y >= 0)], y[y >= 0])
    print(f'{name:28s}', grade(m), flush=True)
