"""GC6D: box finding of two detectors against the objects of the classes seen so far and against every object of the test images"""
import sys, numpy as np
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo.data import DataManager
from yolo.detector import predict
from yolo.evaluation import box_iou
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10'))
items = [d.test[i] for i in np.random.default_rng(0).permutation(len(d.test))[:500]]
def ap(found, truth):
    S, T, n = [], [], 0
    for f, g in zip(found, truth):
        g = np.array(g).reshape(-1, 4); n += len(g); f = f[np.argsort(-f[:, 5])]; used = np.zeros(len(g), bool)
        iou = box_iou(f[:, 1:5], g) if len(g) and len(f) else np.zeros((len(f), max(len(g), 1)))
        for i in range(len(f)):
            v = np.where(used, 0, iou[i]) if len(g) else iou[i]; k = v.argmax(); hit = len(g) and v[k] >= .5
            if hit: used[k] = True
            S.append(f[i, 5]); T.append(bool(hit))
    o = np.argsort(-np.array(S)); tp = np.cumsum(np.array(T)[o]); r, p = tp / n, tp / np.arange(1, len(o) + 1)
    p = np.maximum.accumulate(p[::-1])[::-1]
    return 100 * np.mean([p[r >= x].max() if (r >= x).any() else 0 for x in np.linspace(0, 1, 101)]), 100 * r[-1], n
for a in sys.argv[1:]:
    run, t = a.split(':'); t = int(t); seen = set(d.seen(t - 1))
    found = predict(YOLO(f'logs/yolo26n/gc6d/inc10/{run}/seed0/runs/task{t}/weights/last.pt'), items, dict(image_size=640), None, .001)
    for label, keep in (('seen classes', lambda c: c in seen), ('all objects', lambda c: True)):
        v = ap(found, [[b[1:] for b in x[1] if keep(b[0])] for x in items]); print(f'{run} after task {t}: {label}: AP50 {v[0]:.1f}, found {v[1]:.1f} % of {v[2]}', flush=True)
