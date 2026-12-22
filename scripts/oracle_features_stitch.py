"""Functional test of the maps: layers 0..k of a stream detector, a map on everything that crosses the cut, the rest of the oracle.
mAP50 on 300 test images per dataset over the classes in them.    python scripts/oracle_features_stitch.py [gpu]"""
import json
import os
import sys

sys.argv = sys.argv[:2]
from oracle_features_collect import RUN, SETS, network, sample
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

from yolo.data import DataManager
from yolo.detector import letterbox, predict
from yolo.evaluation import average_precision

data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
test = {d: v for (d, p), v in sample(data).items() if p == 'test'}
maps = {k: (A.float().cuda(), s.float().cuda()) for k, (A, s) in torch.load('logs/oracle_features/maps.pt').items()}
CUTS, KINDS = [2, 4, 6, 8, 10, 13, 16, 19, 22], ['none', 'scale', 'linear', 'linear_gc6d']
nets = {k: network(k) for k in ('oracle', 'finetune3', 'ours3', 'imagenet')}
oracle = list(nets['oracle'].model)
uses = {i: [(i + j if j < 0 else j) for j in ([m.f] if isinstance(m.f, int) else m.f)] for i, m in enumerate(oracle)}
CUTS = {k: sorted({j for i in uses if i > k for j in uses[i] if 0 <= j <= k}) for k in CUTS}
assert all(j in {a for _, a, _ in maps} for v in CUTS.values() for j in v), CUTS
print(CUTS, flush=True)


class Load(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        x, (w, h, px, py) = letterbox(self.items[i][0], 640)
        return x, np.array([[b[0], b[1] * w + px, b[2] * h + py, b[3] * w + px, b[4] * h + py] for b in self.items[i][1]], float)


def run(layers, y, start):
    """runs layers[start:] given the earlier outputs y {index: tensor}"""
    for i in range(start, len(layers)):
        v = [y[j] for j in uses[i]] if i else [y[-1]]
        y[i] = layers[i](v[0] if isinstance(layers[i].f, int) else v)
    return y


def detections(o):
    o = o[0] if isinstance(o, (tuple, list)) else o
    if o.shape[2] != 6:                             # not end to end: the same NMS as ultralytics' predictor
        o = non_max_suppression(o, .001, .7, max_det=100, nc=o.shape[1] - 4)
    o = o[0]
    o = o[o[:, 4] > .001][:100].cpu().numpy()
    return np.c_[o[:, 5], o[:, :4], o[:, 4]]


def points(v, g, classes):
    ap = average_precision(v, g, classes)
    return round(100 * float(np.mean([a[0] for a in ap.values()])), 1)


# output mode of the head: the one that repeats the scores of the normal prediction code
with torch.no_grad():
    few, mode = {d: v[::6] for d, v in test.items()}, {}
    normal = YOLO(RUN['oracle'])
    for d in SETS:
        g = [np.array(b, float).reshape(-1, 5) for _, b in few[d]]
        classes = sorted({int(c) for v in g for c in v[:, 0]})
        mode.setdefault('normal', []).append(points(predict(normal, few[d], dict(image_size=640)), g, classes))
        pixel = [Load(few[d])[i] for i in range(len(few[d]))]
        for e in (True, False):
            oracle[-1].end2end = e
            mode.setdefault(e, []).append(points([detections(nets['oracle'](x[None].cuda())) for x, _ in pixel], [v for _, v in pixel], classes))
print('oracle on 50 images per dataset:', mode, flush=True)
best = min((True, False), key=lambda e: np.abs(np.subtract(mode[e], mode['normal'])).sum())
assert np.abs(np.subtract(mode[best], mode['normal'])).max() < 2, 'the plain oracle does not repeat its scores'
for n in nets.values():
    n.model[-1].end2end = best
print('end2end', best, flush=True)


found, truth = {}, {d: [] for d in SETS}
with torch.no_grad():
    for d in SETS:
        for x, g in torch.utils.data.DataLoader(Load(test[d]), 1, num_workers=4, collate_fn=lambda v: v[0]):
            truth[d].append(g)
            x = x[None].cuda()
            y = {m: run(list(n.model), {-1: x}, 0) for m, n in nets.items()}
            for m in ('oracle', 'finetune3'):
                found.setdefault((m, 'whole', ''), {}).setdefault(d, []).append(detections(y[m][23]))
            for m in ('finetune3', 'ours3', 'imagenet'):
                for k, cross in CUTS.items():
                    if m == 'imagenet' and k > 8:
                        continue
                    for kind in KINDS:
                        z = {}
                        for j in cross:
                            v = y[m][j]
                            A, s = maps[m, j, kind]
                            z[j] = v if kind == 'none' else torch.einsum('bchw,ce->behw', v, A) + s[None, :, None, None]
                        found.setdefault((m, k, kind), {}).setdefault(d, []).append(detections(run(oracle, z, k + 1)[23]))
        print(d, 'done', flush=True)
out = {}
for key, v in found.items():
    out[' '.join(map(str, key))] = r = {}
    for d in SETS:
        ap = average_precision(v[d], truth[d], sorted({int(c) for g in truth[d] for c in g[:, 0]}))
        r[d] = round(100 * float(np.mean([a[0] for a in ap.values()])), 1)
json.dump(out, open('logs/oracle_features/stitch.json', 'w'), indent=1)
tri = lambda v: '/'.join(f'{v[d]:>5}' for d in SETS)
for m in ('oracle', 'finetune3'):
    print(m, 'whole network', tri(out[f'{m} whole ']))
for m in ('finetune3', 'ours3', 'imagenet'):
    print(f'\n## layers 0..k of {m}, rest oracle (hand/core50/gc6d)\n k ' + ' '.join(f'{q:>19}' for q in KINDS))
    for k in CUTS:
        if f'{m} {k} none' in out:
            print(f'{k:>2} ' + ' '.join(f"{tri(out[f'{m} {k} {q}']):>19}" for q in KINDS))
