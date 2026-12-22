"""Where does the cone-native detector (mean + max features) lose old classes? CPU only.   python scripts/native_diagnose2.py <run dir> <task>
Naming accuracy (mean per class, labelled test boxes), per task the classes came from.
  moved / rebuilt (cones written again from training boxes, not allowed) / at home (cones and detector right after task t)
  'own task': the choice is only among the classes of the box's own task (no confusion between tasks)
  parts: the same with a subset of the feature blocks
"""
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
data, rng = DataManager(args), np.random.default_rng(0)
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval()


@torch.no_grad()
def feats(m, items):
    store, out = {}, []
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=4, collate_fn=lambda v: v[0]):
        m(x[None])
        out.append(torch.cat([cn.pooled(store[i], [b], store[i].shape[3] / x.shape[2]) for i in cn.LAYERS], 1))
    [h.remove() for h in hooks]
    return torch.cat(out)


def pick(items, n):
    items = [x for x in items if x[1]]
    items = [items[i] for i in sorted(rng.choice(len(items), min(n, len(items)), replace=False))]
    return [(p, np.array([b[1:] for b in bx])) for p, bx in items], np.array([b[0] for _, bx in items for b in bx])


def memory(t):
    m = cn.ConeMemory()
    m.__dict__.update(torch.load(f'{run}/memory_task{t}.pt', weights_only=False))
    return m


def sub(m, cols):
    s = cn.ConeMemory()
    s.means, s.counts, s.weights = {c: v[cols] for c, v in m.means.items()}, m.counts, m.weights
    s.rays, s.scatter = {c: v[:, cols.numpy()] for c, v in m.rays.items()}, m.scatter[cols][:, cols]
    return s


def accuracy(m, f, y, seen, own=False):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        k = np.isin(y, cl)
        if not k.any():
            continue
        among = cl if own else seen
        p = np.array(among)[m.probabilities(f[k], among)['fused'].argmax(1)]
        out.append(round(100 * float(np.mean([(p == y[k])[y[k] == c].mean() for c in cl if (y == c).any()])), 1))
    return out, round(float(np.mean(out)), 1)


test, ytest = pick(data.test, 600)
now = net(T)
ftest, seen = feats(now, test), data.seen(T - 1)
k = np.isin(ytest, seen)
ftest_, ytest_ = ftest[k], ytest[k]
mv, re = memory(T), cn.ConeMemory()
for t in range(T):
    it, y = pick(data.task_images(t)[0], 300)
    re.write(feats(now, it), y)
torch.save(dict(ftest=ftest_, ytest=ytest_, rebuilt=re.__dict__), f'{run}/diagnose_task{T}.pt')
print('moved            ', accuracy(mv, ftest_, ytest_, seen))
print('moved, own task  ', accuracy(mv, ftest_, ytest_, seen, True))
print('rebuilt          ', accuracy(re, ftest_, ytest_, seen))
print('rebuilt, own task', accuracy(re, ftest_, ytest_, seen, True))
dims, at, blocks = [d for d in [128, 128, 256] for _ in range(2)], 0, []
dims = [ftest.shape[1] // 8 * w for w in (2, 2, 2, 2, 4, 4)] if ftest.shape[1] != 1024 else dims
for d in dims:
    blocks.append(torch.arange(at, at + d)); at += d
names = ['4 mean', '4 max', '6 mean', '6 max', '8 mean', '8 max']
for name, ids in [(n, [i]) for i, n in enumerate(names)] + [('means', [0, 2, 4]), ('maxes', [1, 3, 5]), ('layer 8', [4, 5]), ('layers 6, 8', [2, 3, 4, 5])]:
    cols = torch.cat([blocks[i] for i in ids])
    print(f'{name:12s} moved', accuracy(sub(mv, cols), ftest_[:, cols], ytest_, seen), ' rebuilt', accuracy(sub(re, cols), ftest_[:, cols], ytest_, seen))
for t in range(1, T):
    s = data.seen(t - 1)
    k = np.isin(ytest, s)
    print(f'at home, right after task {t}:', accuracy(memory(t), feats(net(t), test)[k], ytest[k], s))
