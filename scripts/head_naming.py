"""GC6D: naming by a detector's own class head: at every true test box, the class of the best-scoring detection with IoU >= .5
    CUDA_VISIBLE_DEVICES=1 python scripts/head_naming.py <weights>   (same 350 images as scripts/backbone_check.py)"""
import sys, numpy as np
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo.data import DataManager
from yolo.evaluation import box_iou
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); g = np.random.default_rng(0)
items = [x for x in d.test if x[1]]; items = [items[i] for i in g.permutation(len(items))[:350]]
m = YOLO(sys.argv[1]); right = hit = n = 0
for k in range(0, len(items), 16):
    for (p, b), r in zip(items[k:k + 16], m.predict([p for p, _ in items[k:k + 16]], conf=.001, imgsz=640, verbose=False, max_det=300)):
        c, s, x = r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxyn.cpu().numpy(); G = np.array([v[1:] for v in b]); y = np.array([v[0] for v in b])
        iou = box_iou(G, x); near = iou >= .5; n += len(y)
        for i in range(len(y)):
            if near[i].any(): hit += 1; right += c[np.where(near[i], s, -1).argmax()] == y[i]
print(f'own head: right {100*right/n:.1f} % of all {n} true boxes, {100*right/hit:.1f} % of the {hit} it has a box for; class names in the same order: {list(m.names.values())[:3]} / {d.classes[:3]}')
