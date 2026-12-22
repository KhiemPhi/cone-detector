"""Reads logs/oracle_features/features.pt: per layer, how far is each detector from the oracle and which map closes the gap.

cka     similarity to the oracle (1: equal up to rotation and one scale), test images, positions on objects
fit     share of the oracle's variance that is reproduced on test objects. none: as it is; scale: own factor and offset per channel;
        linear: full affine map. Fitted on training images of all three datasets, or of GC6D only (what a learner still has after task 3)
naming  mean per-class accuracy over all classes, on labelled boxes of test images. own: classifier rebuilt on the features of the model;
        mapped: features mapped into the oracle's space and named by the oracle's classifier; unmapped: the same without the map
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

torch.set_num_threads(4)
from yolo.crop_memory import CropMemory

D = torch.load('logs/oracle_features/features.pt', weights_only=False)
G, R, y, layers, names = D['grams'], D['rois'], D['label'].numpy(), D['layers'], D['names']
SETS = ['hand', 'core50', 'gc6d']
part, origin = np.array([p for _, p in D['origin']]), np.array([d for d, _ in D['origin']])
train = part == 'train'
known = sorted(set(y[train].tolist()))
add = lambda keys: [sum(v) for v in zip(*(G[k] for k in keys))]


def fit(m, i, sets, kind):
    n, sx, xx, xy = add([(m, i, d, 'train', r) for d in sets for r in ('object', 'any')])
    sy = add([('oracle', i, d, 'train', r) for d in sets for r in ('object', 'any')])[1]
    mx, my = sx / n, sy / n
    cxx, cxy = xx / n - torch.outer(mx, mx), xy / n - torch.outer(mx, my)
    if kind == 'none':
        return torch.eye(len(mx), dtype=torch.double), torch.zeros_like(mx)
    if kind == 'scale':
        A = torch.diag(cxy.diagonal() / cxx.diagonal().clamp(min=1e-9))
    else:
        A = torch.linalg.solve(cxx + 1e-3 * cxx.diagonal().mean() * torch.eye(len(mx), dtype=torch.double), cxy)
    return A, my - mx @ A


def reproduced(m, i, d, A, s):
    n, sx, xx, xy = G[m, i, d, 'test', 'object']
    _, sy, yy, _ = G['oracle', i, d, 'test', 'object']
    left = yy.trace() - 2 * (A * xy).sum() - 2 * s @ sy + ((xx @ A) * A).sum() + 2 * (sx @ A) @ s + n * s @ s
    return float(1 - left / (yy.trace() - sy @ sy / n))


def cka(m, i, d):
    n, sx, xx, xy = G[m, i, d, 'test', 'object']
    _, sy, yy, _ = G['oracle', i, d, 'test', 'object']
    c = lambda p, u, v: (p / n - torch.outer(u / n, v / n))
    return float(c(xy, sx, sy).norm() ** 2 / (c(xx, sx, sx).norm() * c(yy, sy, sy).norm()))


def classifier(x):
    m = CropMemory(x.shape[1], 1)
    m.write(torch.as_tensor(x[train]), y[train])
    return m


def accuracy(m, x):
    p = m.probabilities(x[~train], known)['mean'].argmax(1)
    hit, out = np.array(known)[p] == y[~train], {}
    for d in SETS:
        k = origin[~train] == d
        out[d] = round(100 * float(np.mean([hit[k & (y[~train] == c)].mean() for c in np.unique(y[~train][k]) if c in known])), 1)
    return out


out, maps = {}, {}
for i in layers:
    oracle = classifier(R['oracle', i].double())
    out[i] = dict(kind=D['kinds'][i], channels=R['oracle', i].shape[1], oracle=accuracy(oracle, R['oracle', i].double()))
    for m in names[1:]:
        if m == 'imagenet' and i > 8:          # no pretrained weights from there on
            continue
        x = R[m, i].double()
        r = out[i][m] = dict(cka={d: round(cka(m, i, d), 3) for d in SETS}, own=accuracy(classifier(x), x), fit={}, mapped={})
        for kind, sets in (('none', SETS), ('scale', SETS), ('linear', SETS), ('linear_gc6d', ['gc6d'])):
            A, s = maps[m, i, kind] = fit(m, i, sets, kind.split('_')[0])
            r['fit'][kind] = {d: round(reproduced(m, i, d, A, s), 3) for d in SETS}
            r['mapped'][kind] = accuracy(oracle, x @ A + s)
    print(i, out[i]['kind'], 'done', flush=True)
json.dump(out, open('logs/oracle_features/analysis.json', 'w'), indent=1)
torch.save(maps, 'logs/oracle_features/maps.pt')
tri = lambda v: '/'.join(f'{v[d]:>5}' for d in SETS)
for title, f in (('similarity to the oracle (CKA)', lambda r: r['cka']), ('naming, classifier rebuilt on own features', lambda r: r['own']), *((f'share of oracle features reproduced, {k}', lambda r, k=k: r['fit'][k]) for k in ('none', 'scale', 'linear', 'linear_gc6d')),
                 *((f'naming by the oracle classifier after map: {k}', lambda r, k=k: r['mapped'][k]) for k in ('none', 'scale', 'linear', 'linear_gc6d'))):
    print(f'\n## {title}   (hand/core50/gc6d)\nlayer      oracle naming       ' + ' '.join(f'{m:>19}' for m in names[1:]))
    for i in layers:
        print(f"{i:>2} {out[i]['kind']:<6} {tri(out[i]['oracle']):>19} " + ' '.join(f"{tri(f(out[i][m])) if m in out[i] else '-':>19}" for m in names[1:]))
