"""Readouts on saved test features (CPU): python scripts/native_readout_test.py <run dir> <task>. Naming accuracy among all seen classes, mean over tasks."""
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
d = torch.load(f'{run}/diagnose_task{T}.pt', weights_only=False)
f, y, seen = d['ftest'].double(), d['ytest'], data.seen(T - 1)
mems = {}
for name, state in (('moved', torch.load(f'{run}/memory_task{T}.pt', weights_only=False)), ('rebuilt', d['rebuilt'])):
    mems[name] = cn.ConeMemory(); mems[name].__dict__.update(state)


def acc(scores):
    p = np.array(seen)[scores.argmax(1).numpy()]
    out = [np.mean([(p == y)[y == c].mean() for c in data.tasks[t] if (y == c).any()]) for t in range(T)]
    return [round(100 * v, 1) for v in out], round(100 * float(np.mean(out)), 1)


def lda(m, shrink, rays=True, top=None, task_prior=False):
    s = m.spread()
    S = m.scatter / sum(m.counts.values()) / s[:, None] / s
    q, means = f / s, torch.stack([m.means[c] for c in seen]) / s
    if top:                                                         # the directions that separate the class means best
        val, vec = torch.linalg.eigh(S + .05 * torch.eye(len(S), dtype=S.dtype))
        W = vec / val.sqrt()
        u, _, _ = torch.linalg.svd(((means - means.mean(0)) @ W).T, full_matrices=False)
        B = W @ u[:, :top]
        q, means, P = q @ B, means @ B, torch.eye(top, dtype=S.dtype)
        rs = [torch.from_numpy(m.rays[c]) / s @ B for c in seen]
    else:
        P = torch.linalg.inv((1 - shrink) * S + shrink * torch.eye(len(S), dtype=S.dtype))
        rs = [torch.from_numpy(m.rays[c]) / s for c in seen]
    g = lambda v: q @ (v @ P).T - .5 * ((v @ P) * v).sum(1)
    z = lambda v: (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-9)
    a = g(means)
    return z(a) + z(torch.stack([g(r).max(1).values for r in rs], 1)) if rays else a


for name, m in mems.items():
    print(name)
    for shrink in (.05, .1, .3, .6, .9):
        print(f'  shrink {shrink}: fused', acc(lda(m, shrink)), ' means', acc(lda(m, shrink, False)))
    for top in (16, 32, 43):
        print(f'  top {top} separating directions: fused', acc(lda(m, 0, True, top)), ' means', acc(lda(m, 0, False, top)))
    s = m.spread()
    c = torch.nn.functional.normalize((f - torch.stack(list(m.means.values())).mean(0)) / s, dim=1) @ torch.nn.functional.normalize((torch.stack([m.means[c] for c in seen]) - torch.stack(list(m.means.values())).mean(0)) / s, dim=1).T
    print('  cosine to the means:', acc(c))
