"""Where do the recipes of version 6 (yolo/cone_parts.py) lose? CPU only.   python scripts/parts_diagnose.py <run dir> <task>
Naming accuracy (mean per class, labelled test boxes) per task the classes came from:
  stored (recipes as written, never moved) / rebuilt (written again from training boxes with the present detector, not allowed)
  raw: the same rebuilt, on the mean + max box features without the part layer
  drift: cosine between the description of the same old test boxes under the detector of their task and under the present one
"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
torch.set_num_threads(8)
from yolo import cone_native as cn
from yolo import cone_parts as cp
from yolo.data import DataManager

run, T = sys.argv[1], int(sys.argv[2])
args = json.load(open(run + '/results.json'))['settings'] if os.path.exists(run + '/results.json') else None
data, rng = DataManager(args), np.random.default_rng(0)
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval()


def parts(t, m):
    dims = [m.model[i].cv2.conv.out_channels for i in cn.LAYERS]
    return cp.PartLayer.load(dims, torch.load(f'{run}/parts_task{t}.pt', map_location='cpu')).eval()


@torch.no_grad()
def feats(m, p, items):
    store, out, raw = {}, [], []
    hooks = cp.hooked(m, store)
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=4, collate_fn=lambda v: v[0]):
        m(x[None])
        g = cp.grids(store, torch.cat([torch.zeros(len(b), 1), b], 1), x.shape[2])
        out.append(p(g)[0])
        raw.append(torch.cat([v for a in g for v in (a.mean((2, 3)), a.amax((2, 3)))], 1))
    [h.remove() for h in hooks]
    return torch.cat(out), torch.cat(raw)


def pick(items, n):
    items = [x for x in items if x[1]]
    items = [items[i] for i in sorted(rng.choice(len(items), min(n, len(items)), replace=False))]
    return [(p, np.array([b[1:] for b in bx])) for p, bx in items], np.array([b[0] for _, bx in items for b in bx])


def memory(t):
    m = cn.ConeMemory()
    m.__dict__.update(torch.load(f'{run}/memory_task{t}.pt', weights_only=False))
    return m


def accuracy(m, f, y, seen, own=False, key='fused'):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        k = np.isin(y, cl)
        if not k.any():
            continue
        among = cl if own else seen
        p = np.array(among)[m.probabilities(f[k], among)[key].argmax(1)]
        out.append(round(100 * float(np.mean([(p == y[k])[y[k] == c].mean() for c in cl if (y == c).any()])), 1))
    return out, round(float(np.mean(out)), 1)


test, ytest = pick(data.test, 600)
seen = data.seen(T - 1)
k = np.isin(ytest, seen)
now = net(T)
pnow = parts(T, now)
f, raw = feats(now, pnow, test)
mv, re, rr = memory(T), cn.ConeMemory(), cn.ConeMemory()
for t in range(T):
    it, y = pick(data.task_images(t)[0], 300)
    a, b = feats(now, pnow, it)
    re.write(a, y), rr.write(b, y)
for name, m, x in [('stored ', mv, f), ('rebuilt', re, f), ('raw rebuilt', rr, raw)]:
    for key in ['fused', 'mean']:
        print(f'{name:12s} {key:6s}', accuracy(m, x[k], ytest[k], seen, key=key), ' own task', accuracy(m, x[k], ytest[k], seen, True, key))
for t in range(1, T):
    s = data.seen(t - 1)
    kk = np.isin(ytest, s)
    old = net(t)
    g0 = feats(old, parts(t, old), test)[0]
    g = F.pad(g0, (0, f.shape[1] - g0.shape[1]))             # new parts: silent then
    print(f'at home, right after task {t}:', accuracy(memory(t), g0[kk], ytest[kk], s))
    own = np.isin(ytest, data.tasks[t - 1])
    h = feats(now, parts(t, now), test)[0]; h = F.pad(h, (0, f.shape[1] - h.shape[1]))                 # the old parts on the present features
    c = lambda u, v: round(float(F.cosine_similarity(u[own], v[own]).mean()), 3)
    e = lambda u, v: round(float((u[own] - v[own]).pow(2).sum() / v[own].pow(2).sum()), 3)
    print(f'  boxes of task {t}: description then vs now: cosine {c(f, g)}, error {e(f, g)};  old parts on the present features vs then: cosine {c(h, g)}, error {e(h, g)}')
    print(f'  for scale: cosine between the mean descriptions of two classes of task {t} (then):',
          round(float(np.mean([F.cosine_similarity(g[ytest == a].mean(0), g[ytest == b].mean(0), 0) for a in data.tasks[t - 1] for b in data.tasks[t - 1] if a < b and (ytest == a).any() and (ytest == b).any()])), 3))
if T == 2:                                                  # what a fitted map on the recipes would give, and what no drift at all would give
    old = net(1)
    pold = parts(1, old)
    it, y = pick(data.task_images(1)[0], 300)
    u, v = feats(old, pold, it)[0], feats(now, pnow, it)[0]
    A, b = cn.linear(u.double(), v.double())
    print('map old -> new on the boxes of task 2: error', round(float(((u.double() @ A + b - v) ** 2).sum() / ((v - v.mean(0)) ** 2).sum()), 3))
    m = memory(1)
    m.move(A, b)
    m.write(v, y)
    print('moved by the map', accuracy(m, f[k], ytest[k], seen), ' own task', accuracy(m, f[k], ytest[k], seen, True))
    mix = f.clone()
    own = np.isin(ytest, data.tasks[0])
    mix[own] = g[own]
    print('stored, old boxes described as then (no drift)', accuracy(mv, mix[k], ytest[k], seen), ' own task', accuracy(mv, mix[k], ytest[k], seen, True))
    conf = np.array(seen)[mv.probabilities(f[k], seen)['fused'].argmax(1)]
    yk = ytest[k]
    o = np.isin(yk, data.tasks[0])
    print('stored: task-1 boxes named as a task-2 class:', round(100 * float(np.isin(conf[o], data.tasks[1]).mean()), 1), '%;  task-2 boxes named as a task-1 class:', round(100 * float(np.isin(conf[~o], data.tasks[0]).mean()), 1), '%')
    w = f.shape[1] - g0.shape[1]
    if w:
        sh = lambda q: round(100 * float(f[q][:, -w:].pow(2).sum() / f[q].pow(2).sum()), 1)
        print('share of the description carried by the new parts: task-1 boxes', sh(own), '%, task-2 boxes', sh(np.isin(ytest, data.tasks[1])), '%')
    print('norms: task-1 boxes then', round(float(g[own].norm(dim=1).mean()), 3), 'now', round(float(f[own].norm(dim=1).mean()), 3), ' task-2 boxes now', round(float(f[np.isin(ytest, data.tasks[1])].norm(dim=1).mean()), 3))
    # first impressions: every class is judged in the description of the detector that learned it (one snapshot per task kept)
    def logits(m, q, classes, rays=True):
        s = m.spread()
        S = m.scatter / sum(m.counts.values()) / s[:, None] / s
        P = torch.linalg.inv(.7 * S + .3 * torch.eye(len(S), dtype=S.dtype))
        q = q.double() / s
        d = lambda r: -.5 * (((q[:, None] - r[None]) @ P) * (q[:, None] - r[None])).sum(2)
        a = d(torch.stack([m.means[c] for c in classes]) / s)
        return a if not rays else torch.stack([torch.maximum(a[:, i], d(torch.from_numpy(m.rays[c]) / s).max(1).values) for i, c in enumerate(classes)], 1)
    for rays in (False, True):
        L = torch.cat([logits(memory(1), g0[k], data.tasks[0], rays), logits(mv, f[k], data.tasks[1], rays)], 1)
        order = np.array(list(data.tasks[0]) + list(data.tasks[1]))
        p, out = order[L.argmax(1).numpy()], []
        for t in range(2):
            out.append(round(100 * float(np.mean([(p == yk)[yk == c].mean() for c in data.tasks[t] if (yk == c).any()])), 1))
        print('first impressions (each class judged by the detector of its task)', 'with rays' if rays else 'means only', out, round(float(np.mean(out)), 1))
        L = torch.cat([logits(mv, f[k], data.tasks[0], rays), logits(mv, f[k], data.tasks[1], rays)], 1)
        p, out = order[L.argmax(1).numpy()], []
        for t in range(2):
            out.append(round(100 * float(np.mean([(p == yk)[yk == c].mean() for c in data.tasks[t] if (yk == c).any()])), 1))
        print('   same readout, present detector only', out, round(float(np.mean(out)), 1))
    # readouts on the stored recipes: how much of the scatter is trusted (1 = LDA, 0 = distance per channel), and the cosine the training uses
    def named(L):
        p, out = np.array(seen)[L.argmax(1).numpy()], []
        for t in range(2):
            out.append(round(100 * float(np.mean([(p == yk)[yk == c].mean() for c in data.tasks[t] if (yk == c).any()])), 1))
        return out, round(float(np.mean(out)), 1)
    s = mv.spread()
    S = mv.scatter / sum(mv.counts.values()) / s[:, None] / s
    q, M = f[k].double() / s, torch.stack([mv.means[c] for c in seen]) / s
    for w in (.95, .7, .4, .2, .1, .03, 0.):
        P = torch.linalg.inv(w * S + (1 - w) * torch.eye(len(S), dtype=S.dtype))
        print(f'stored, trust in the scatter {w}:', named(q @ (M @ P).T - .5 * ((M @ P) * M).sum(1)), '  no drift:', named((mix[k].double() / s) @ (M @ P).T - .5 * ((M @ P) * M).sum(1)))
    c = torch.stack([mv.means[x] for x in data.tasks[0]]).mean(0)
    unit = lambda v: F.normalize((v.double() - c) / s, dim=-1)
    cos = torch.stack([torch.maximum(unit(f[k]) @ unit(mv.means[x]), (unit(f[k]) @ unit(torch.from_numpy(mv.rays[x])).T).max(1).values) for x in seen], 1)
    print('stored, cosine as in the training loss (centre of task 1):', named(cos))
    torch.save(dict(f=f, g=g, raw=raw, y=ytest, k=k, memory=mv.__dict__), f'{run}/parts_diagnose_task{T}.pt')
