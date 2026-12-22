"""Recipes that never move (CPU): python scripts/parts_pinned_test.py <run dir> <task>     needs move_test_task<T>.pt and diagnose_task<T>.pt
A code space is fixed at task 1 (k directions of the box features of detector 1). Every later detector t gets a read-out, features_t -> code,
fitted on the images of task t only, with the codes of detector t-1 as target ("the parts must answer the same"). Classes are written once,
as codes, when they arrive, and never touched again. Test boxes are coded by the last read-out. Compared with the moved cones of the same
stream (features space, joint map) and with cones rebuilt from old images. Naming accuracy among all seen classes, per task of the classes.
'grown': at every task g new directions are added (what the code so far does not explain in the features of the new detector); a class is
compared on the directions that existed when it was written."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
torch.set_num_threads(8)
from yolo import cone_native as cn
from yolo.data import DataManager

run, T = sys.argv[1], int(sys.argv[2])
data = DataManager(json.load(open(run + '/results.json'))['settings'])
cache = torch.load(f'{run}/move_test_task{T}.pt', weights_only=False)
d = torch.load(f'{run}/diagnose_task{T}.pt', weights_only=False)
ftest, ytest, seen = d['ftest'].double(), d['ytest'], data.seen(T - 1)


def by_task(p):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        k = np.isin(ytest, cl)
        out.append(round(100 * float(np.mean([(p == ytest)[ytest == c].mean() for c in cl if (ytest == c).any()])), 1))
    return out, round(float(np.mean(out)), 1)


def grade(m, f):
    return by_task(np.array(seen)[m.probabilities(f, seen)['fused'].argmax(1)])


def ridge(u, v, lam=.01):
    mu, mv, s = u.mean(0), v.mean(0), u.std(0).clamp(min=1e-6)
    a = (u - mu) / s
    A = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(u.shape[1], dtype=u.dtype), a.T @ (v - mv)) / s[:, None]
    return A, mv - mu @ A


re = cn.ConeMemory(); re.__dict__.update(d['rebuilt'])
print('rebuilt from old images (not allowed)', grade(re, ftest))
m = cn.ConeMemory()
for c in cache:
    new, y = c['new'].double(), c['labels']
    if c['old'] is not None:
        m.move(*ridge(c['old'].double(), new))
    m.write(c['new'][torch.from_numpy(y >= 0)], y[y >= 0])
print('moved cones, joint map               ', grade(m, ftest))

f1 = cache[0]['new'].double()
mu, sd = f1.mean(0), f1.std(0).clamp(min=1e-6)
_, S, V = torch.linalg.svd((f1 - mu) / sd, full_matrices=False)
for k in (16, 32, 64, 128, 256, 512):
    for lam in (.01, .1):
        A, b = V[:k].T / sd[:, None], -(mu / sd) @ V[:k].T          # read-out of detector 1
        m = cn.ConeMemory()
        for t, c in enumerate(cache):
            new, y = c['new'].double(), c['labels']
            if t:
                A, b = ridge(new, c['old'].double() @ A + b, lam)   # detector t must give the codes detector t-1 gave, on the images of task t
            z = new @ A + b
            m.write(z[torch.from_numpy(y >= 0)], y[y >= 0])
        print(f'pinned code, {k:4d} directions, ridge {lam}:', grade(m, ftest @ A + b), flush=True)

# grown vocabulary, compared on the directions a class was written in; diagonal spread
for k, g in ((64, 16), (64, 32), (128, 32)):
    A, b = V[:k].T / sd[:, None], -(mu / sd) @ V[:k].T
    means, var, n, dims = {}, 0, 0, {}
    for t, c in enumerate(cache):
        new, y = c['new'].double(), c['labels']
        if t:
            A, b = ridge(new, c['old'].double() @ A + b, .01)
            z = new @ A + b
            s = (new - new.mean(0)) / new.std(0).clamp(min=1e-6)
            back = torch.linalg.lstsq(torch.cat([z - z.mean(0), torch.ones(len(z), 1, dtype=z.dtype)], 1), s).solution
            r = s - torch.cat([z - z.mean(0), torch.ones(len(z), 1, dtype=z.dtype)], 1) @ back
            Vr = torch.linalg.svd(r, full_matrices=False)[2][:g]
            G = Vr.T / new.std(0).clamp(min=1e-6)[:, None]
            A, b = torch.cat([A, G], 1), torch.cat([b, -new.mean(0) @ G])
            var = torch.cat([var, torch.zeros(g, dtype=var.dtype)]) if torch.is_tensor(var) else var
        z = new @ A + b
        v = torch.zeros(A.shape[1], dtype=z.dtype)
        for cl in np.unique(y[y >= 0]).tolist():
            q = z[torch.from_numpy(y == cl)]
            means[cl], dims[cl] = q.mean(0), A.shape[1]
            v += (q - q.mean(0)).pow(2).sum(0); n += len(q)
        var = (var if torch.is_tensor(var) else 0) + v
        cnt = (cnt if t else 0) + 0
    z = ftest @ A + b
    spread = (var / n).sqrt().clamp(min=1e-6)        # rough: later directions have fewer boxes behind them
    score = torch.stack([-(((z[:, :dims[c]] - means[c]) / spread[:dims[c]]) ** 2).mean(1) for c in seen], 1)
    print(f'grown code, {k} + {g} per task ({A.shape[1]} at the end):', by_task(np.array(seen)[score.argmax(1).numpy()]), flush=True)
