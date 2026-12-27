"""GC6D: how well do the box features of a detector name the true test boxes, with cones written afresh from training boxes of all tasks?
    CUDA_VISIBLE_DEVICES=1 python scripts/backbone_check.py <label=weights> ... [layers=4,6,8]"""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from ultralytics import YOLO
import yolo.cone_native as cn
from yolo.data import DataManager
args = sys.argv[1:]
if args[-1].startswith('layers='): cn.LAYERS = tuple(int(v) for v in args.pop()[7:].split(','))
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); T = d.nb_tasks; g = np.random.default_rng(0)
pick = lambda x, n: [x[i] for i in g.permutation(len(x))[:n]]
split = lambda items: ([(p, np.array([v[1:] for v in b])) for p, b in items], np.array([v[0] for _, b in items for v in b]))
te = split(pick([x for x in d.test if x[1]], 350)); tr = split([x for t in range(T) for x in pick([x for x in d.task_images(t)[0] if x[1]], 150)])
names, nets = [], []
for a in args:
    k, w = a.split('='); names.append(k); nets.append(YOLO(w).model.float().cuda().eval())
f, q = cn.box_features(nets, tr[0], 640, workers=6), cn.box_features(nets, te[0], 640, workers=6)
for k, a, b in zip(names, f, q):
    m = cn.ConeMemory(); m.write(a, tr[1]); cl = np.array(sorted(m.means)); p = m.probabilities(b, list(cl))['fused']; o = np.argsort(-p, 1)
    print(f'{k} layers {cn.LAYERS}: named right {100*(cl[o[:, 0]] == te[1]).mean():.1f} %, within 5 guesses {100*(cl[o[:, :5]] == te[1][:, None]).any(1).mean():.1f} %  ({a.shape[1]} numbers per box)', flush=True)
