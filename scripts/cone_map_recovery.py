"""Can cones written with the old detector be carried to the new one without any old feature or image?   (CPU, logs/oracle_features/features.pt)

Stream hand -> CORe50 -> GC6D. The memory (class means, up to 8 rays, pooled scatter; unit features of one layer) is written with the detector
after task t-1 on the training boxes of tasks < t. The map old -> new features is fitted on boxes of task t only. Test: labelled boxes of the
OLD datasets, features of the NEW detector, all classes of tasks <= t as candidates (those of task t written with the new detector).
  none      cones used as they are
  current   ridge map towards the identity, pairs of task t only
  cones     the same pairs plus the stored cones (means, rays, scatter) as pairs (x, x): where task t says nothing, old directions stay put
  oldimages map fitted on pairs of the old boxes themselves (not available to a learner): the best linear map
  rebuilt   memory written again with the new detector (not available): upper limit
  frozen    ImageNet layers that never change (0-8 only): cones stay valid without any map
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

torch.set_num_threads(8)
from yolo.crop_memory import CropMemory

D = torch.load('logs/oracle_features/features.pt', weights_only=False)
R, y, layers = D['rois'], D['label'].numpy(), D['layers']
SETS = ['hand', 'core50', 'gc6d']
origin, train = np.array([d for d, _ in D['origin']]), np.array([p for _, p in D['origin']]) == 'train'
unit = lambda x: torch.nn.functional.normalize(x.double(), dim=1)
cov = lambda a, b: (a - a.mean(0)).T @ (b - b.mean(0)) / len(a)


def write(x, k):
    m = CropMemory(x.shape[1], 8)
    m.write(x[torch.from_numpy(k)], y[k])
    return m


def moved(m, A, s):
    n = CropMemory(len(A), 8)
    n.means, n.counts = {c: v @ A + s for c, v in m.means.items()}, dict(m.counts)
    n.rays = {c: (torch.as_tensor(v).double() @ A + s).numpy() for c, v in m.rays.items()}
    n.weights, n.scatter = dict(m.weights), A.T @ m.scatter @ A
    return n


def solve(cxx, cxy, mx, my):
    e = .01 * cxx.diagonal().mean() * torch.eye(len(mx), dtype=torch.double)
    A = torch.linalg.solve(cxx + e, cxy + e)
    return A, my - mx @ A


def joined(m, x, k):
    """task t written into a copy of the memory; classes that return are merged, as in the method"""
    n = moved(m, torch.eye(len(m.scatter), dtype=torch.double), torch.zeros(len(m.scatter), dtype=torch.double))
    n.write(x[torch.from_numpy(k)], y[k])
    return n


def accuracy(m, x, k):
    known = sorted(m.means)
    k = k & np.isin(y, known)
    p = m.probabilities(x[torch.from_numpy(k)], known)['fused'].argmax(1)
    hit = np.array(known)[p] == y[k]
    return round(100 * float(np.mean([hit[y[k] == c].mean() for c in np.unique(y[k])])), 1)


out = {}
for run in ('finetune', 'ours'):
    for t in (2, 3):
        new_set, old_sets = SETS[t - 1], SETS[:t - 1]
        is_old, is_new = np.isin(origin, old_sets), origin == new_set
        print(f'\n## {run}, detector {t - 1} -> {t}: naming of ' + '/'.join(old_sets) + ' boxes\nlayer  ' + ' '.join(f'{v:>12}' for v in ('before', 'none', 'current', 'cones', 'oldimages', 'rebuilt', 'frozen')))
        for i in layers:
            a, b = unit(R[f'{run}{t - 1}', i]), unit(R[f'{run}{t}', i])
            m, new = write(a, train & is_old), train & is_new
            xn, yn = a[torch.from_numpy(train & is_new)], b[torch.from_numpy(train & is_new)]
            xo, yo = a[torch.from_numpy(train & is_old)], b[torch.from_numpy(train & is_old)]
            maps = dict(current=solve(cov(xn, xn), cov(xn, yn), xn.mean(0), yn.mean(0)), oldimages=solve(cov(xo, xo), cov(xo, yo), xo.mean(0), yo.mean(0)))
            # second moments of the old features from the memory alone: rays with their weights + scatter around the class means
            w = torch.cat([torch.as_tensor(m.weights[c], dtype=torch.double) for c in m.means])
            rays = torch.cat([torch.as_tensor(m.rays[c]).double() for c in m.means])
            n0 = w.sum()
            mean = (w[:, None] * rays).sum(0) / n0
            means, cnt = torch.stack([m.means[c] for c in m.means]), torch.tensor([m.counts[c] for c in m.means], dtype=torch.double)
            second = (m.scatter + (cnt[:, None] * means).T @ means) / cnt.sum()
            # equal weight for the pairs of the new task and the stored ones
            mx, my = (xn.mean(0) + mean) / 2, (yn.mean(0) + mean) / 2
            xx = (xn.T @ xn / len(xn) + second) / 2 - torch.outer(mx, mx)
            xy = (xn.T @ yn / len(xn) + second) / 2 - torch.outer(mx, my)
            maps['cones'] = solve(xx, xy, mx, my)
            r = out[f'{run} {t} {i}'] = {}
            rebuilt = joined(write(b, train & is_old), b, new)
            frozen = unit(R['imagenet', i]) if i <= 8 else None
            for name, mem, x in (('before', m, a), ('none', joined(m, b, new), b), *((k, joined(moved(m, *maps[k]), b, new), b) for k in ('current', 'cones', 'oldimages')), ('rebuilt', rebuilt, b),
                                 *([('frozen', joined(write(frozen, train & is_old), frozen, new), frozen)] if i <= 8 else [])):
                r[name] = {d: accuracy(mem, x, ~train & (origin == d)) for d in old_sets}
            print(f"{i:>2} {D['kinds'][i]:<5}" + ' '.join(f"{'/'.join(str(v) for v in r.get(k, {}).values()):>12}" for k in ('before', 'none', 'current', 'cones', 'oldimages', 'rebuilt', 'frozen')), flush=True)
json.dump(out, open('logs/oracle_features/cone_map.json', 'w'), indent=1)
