"""Cones carried by the network's own new weights instead of a fitted map.     python scripts/cone_push.py [gpu]

Detector after task t-1 up to layer c (as if frozen there), layers c+1..10 of the detector after task t on top. Old classes are stored at
layer c only: per class up to 8 rays (k-means centres of box features) with weights, and one pooled spread around the rays.
Test: labelled test boxes of the old datasets, all classes seen so far, real features of the spliced network at layer k.
  stale   cones written at layer k of the old detector
  fitted  the same, moved by a linear map fitted on training boxes of the new task (old layer k -> new layer k)
  rays    the stored rays pushed through the new layers c+1..k, as maps of constant value; no spread: that of the new task is used
  pushed  40 samples per class (ray + random draw from the stored spread) pushed the same way
  linear  like `pushed`, but the new layers replaced by their tangent (one matrix) at the mean of all stored rays: pure cone transport
  rebuilt written from old training boxes with the new layers (not available to a learner)
"""
import json
import os
import sys
import time

from oracle_features_collect import SETS, Load, network, sample
import numpy as np
import torch
import torchvision
from sklearn.cluster import KMeans

from yolo.crop_memory import CropMemory
from yolo.data import DataManager

DRAWS, LAST = 40, 10
data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
D = torch.load('logs/oracle_features/features.pt', weights_only=False)
R, y = D['rois'], D['label'].numpy()
origin, train = np.array([d for d, _ in D['origin']]), np.array([p for _, p in D['origin']]) == 'train'
nets = {t: list(network(f'finetune{t}').model) for t in (1, 2, 3)}
cases, file = [(t, c) for t in (2, 3) for c in (2, 4, 6)], 'logs/dimension_study/spliced.pt'
if os.path.exists(file):
    Z = torch.load(file)
else:
    Z, labels, start = {}, [], time.time()
    with torch.no_grad():
        for (d, part), v in sample(data).items():
            for x, b, q in torch.utils.data.DataLoader(Load(v), 1, num_workers=4, collate_fn=lambda z: z[0]):
                x, b = x[None].cuda(), b.cuda()
                labels.append(q)
                old = {}
                for t in (1, 2):
                    h = x
                    for i in range(7):
                        h = old[t, i] = nets[t][i](h)
                for t, c in cases:
                    h = old[t - 1, c]
                    for i in range(c + 1, LAST + 1):
                        h = nets[t][i](h)
                        Z.setdefault((t, c, i), []).append(torchvision.ops.roi_align(h, [b], 7, h.shape[3] / x.shape[3], 2, True).mean((2, 3)).cpu())
            print(d, part, f'{(time.time() - start) / 60:.1f} min', flush=True)
    assert np.array_equal(torch.cat(labels).numpy(), y)
    Z = {k: torch.cat(v) for k, v in Z.items()}
    torch.save(Z, file)
T = torch.from_numpy


@torch.no_grad()
def push(x, t, c, k):
    out = []
    for p in x.float().split(64):
        h = p.cuda()[:, :, None, None].expand(-1, -1, 16, 16)
        for i in range(c + 1, k + 1):
            h = nets[t][i](h)
        out.append(h[:, :, h.shape[2] // 2, h.shape[3] // 2].double().cpu())
    return torch.cat(out)


def accuracy(parts, test, sets):
    m = CropMemory(test.shape[1], 8)
    for x, q in parts:
        m.write(x, q)
    return read(m, test, sets)


def read(m, test, sets):
    known, out = sorted(m.means), []
    for d in sets:
        k = ~train & (origin == d) & np.isin(y, known)
        hit = np.array(known)[m.probabilities(test[T(k)], known)['fused'].argmax(1)] == y[k]
        out.append(round(100 * float(np.mean([hit[y[k] == c].mean() for c in np.unique(y[k])])), 1))
    return out


result = {}
for t, c in cases:
    olds, new = SETS[:t - 1], SETS[t - 1]
    is_old, is_new = train & np.isin(origin, olds), train & (origin == new)
    a = R[f'finetune{t - 1}', c].double()
    rng, rays, weight, owner, left = np.random.default_rng(0), [], [], [], []
    for q in np.unique(y[is_old]):
        z = a[T(is_old & (y == q))].numpy()
        km = KMeans(min(8, len(z)), n_init=4, random_state=0).fit(z)
        rays.append(km.cluster_centers_)
        weight.append(np.bincount(km.labels_, minlength=len(rays[-1])) / len(z))
        owner += [q] * len(rays[-1])
        left.append(z - km.cluster_centers_[km.labels_])
    S = np.cov(np.concatenate(left).T)
    val, vec = np.linalg.eigh(S)
    root = vec * np.sqrt(np.clip(val, 0, None))
    x, q = [], []
    for r, w, l in zip(rays, weight, np.unique(y[is_old])):
        x.append(r[rng.choice(len(r), DRAWS, p=w)] + rng.standard_normal((DRAWS, len(S))) @ root.T)
        q += [l] * DRAWS
    x, q, allrays, owner = T(np.concatenate(x)), np.array(q), T(np.concatenate(rays)), np.array(owner)
    print(f'\n## fine-tuned detector {t - 1}->{t}, layers 0..{c} frozen, old classes of {"/".join(olds)}\nlayer       stale      fitted        rays      linear      pushed     rebuilt   fit of pushed class means (R2)', flush=True)
    for k in range(c + 1, LAST + 1):
        z, o = Z[t, c, k].double(), R[f'finetune{t - 1}', k].double()
        fresh = (z[T(is_new)], y[is_new])
        u, v = o[T(is_new)], z[T(is_new)]
        mu, mv = u.mean(0), v.mean(0)
        g = (u - mu).T @ (u - mu)
        A = torch.linalg.solve(g + .01 * g.diagonal().mean() * torch.eye(len(g), dtype=g.dtype), (u - mu).T @ (v - mv))
        p = push(x, t, c, k)
        base = allrays.mean(0)
        step = 1e-2 * float(a.std())
        J = (push(base + step * torch.eye(len(base), dtype=torch.double), t, c, k) - push(base - step * torch.eye(len(base), dtype=torch.double), t, c, k)) / (2 * step)
        tangent = push(base[None], t, c, k) + (x - base) @ J
        r = result[f'{t} {c} {k}'] = dict(stale=accuracy([(o[T(is_old)], y[is_old]), fresh], z, olds), fitted=accuracy([((o[T(is_old)] - mu) @ A + mv, y[is_old]), fresh], z, olds),
                                          rays=accuracy([(push(allrays, t, c, k), owner), fresh], z, olds), linear=accuracy([(tangent, q), fresh], z, olds),
                                          pushed=accuracy([(p, q), fresh], z, olds), rebuilt=accuracy([(z[T(is_old)], y[is_old]), fresh], z, olds))
        cl = np.unique(q)
        m1, m2 = torch.stack([p[T(q == l)].mean(0) for l in cl]), torch.stack([z[T(is_old & (y == l))].mean(0) for l in cl])
        r['r2'] = round(float(1 - (m1 - m2).pow(2).sum() / (m2 - m2.mean(0)).pow(2).sum()), 2)
        print(f'{k:>3}  ' + ' '.join(f"{'/'.join(map(str, r[n])):>11}" for n in ('stale', 'fitted', 'rays', 'linear', 'pushed', 'rebuilt')) + f"   {r['r2']}", flush=True)
json.dump(result, open('logs/dimension_study/cone_push.json', 'w'), indent=1)
