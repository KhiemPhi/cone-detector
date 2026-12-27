"""Unlabelled boxes the previous detector finds in a new task's images: are they old objects, and do the old cones name them right?
    CUDA_VISIBLE_DEVICES=1 python scripts/pseudo_name_check.py <run dir> <task, 1-based> [images]   (GC6D; truth = labels of the same image under other tasks)"""
import sys, json, numpy as np, torch
sys.path.insert(0, '.')
from collections import defaultdict
from ultralytics import YOLO
from yolo.cone_native import ConeMemory, box_features, known
from yolo.data import DataManager, run_and_frame
from yolo.detector import predict
from yolo.evaluation import box_iou
run, t, n = sys.argv[1], int(sys.argv[2]) - 1, int(sys.argv[3]) if len(sys.argv) > 3 else 300
data = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10'))
truth = defaultdict(list)
for k in range(data.nb_tasks):
    for part in data.task_images(k):
        for p, b in part:
            truth[run_and_frame(p)[1]] += b
items = [data.task_images(t)[0][i] for i in np.random.default_rng(0).permutation(len(data.task_images(t)[0]))[:n]]
w = f'{run}/runs/task{t}/weights/last.pt'
memory = ConeMemory(); memory.__dict__.update(torch.load(f'{run}/memory_task{t}.pt', weights_only=False))
found = predict(YOLO(w), items, dict(image_size=640), None, .5)
rows = []
for (p, b), f in zip(items, found):
    if len(f) and len(b):
        f = f[box_iou(f[:, 1:5], np.array([v[1:] for v in b])).max(1) < .5]
    rows.append((p, f[:, 1:5]))
q = box_features([YOLO(w).model.float().cuda().eval()], rows, 640)[0]
classes = sorted(memory.means)
prob = memory.probabilities(q, classes)['fused']
top2 = np.sort(prob, 1)[:, -2:]
sure, k = (top2[:, 1] / (top2[:, 0] + 1e-12)), known(memory, q, classes, 2.)
name, real = np.array(classes)[prob.argmax(1)], []
for p, b in rows:
    g = np.array(truth[run_and_frame(p)[1]], float).reshape(-1, 5)
    for x in b:
        i = box_iou(x[None], g[:, 1:])[0] if len(g) else np.zeros(1)
        real.append(int(g[i.argmax(), 0]) if i.max() >= .5 else -1)
real = np.array(real); old = np.isin(real, classes)
print(f'{len(real)} unlabelled boxes in {len(items)} images: old object {100*old.mean():.0f} %, future object {100*((real>=0)&~old).mean():.0f} %, no truth known {100*(real<0).mean():.0f} %')
print(f'named right among old objects: {100*(name==real)[old].mean():.1f} %')
lab = real >= 0
for label, s in (('top/second probability', sure), ('that x known', sure * k)):
    o = np.argsort(-s[lab]); r = (name == real)[lab][o]
    print(label, '| right among the most confident:', ', '.join(f'{int(100*c)} %: {100*r[:max(int(c*len(r)),1)].mean():.0f}' for c in (.1, .25, .5, 1)))
