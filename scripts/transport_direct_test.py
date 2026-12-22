"""One move instead of many: every task's cones are kept as written by the detector of their task (that detector is kept, no images),
and moved in ONE step to the present detector with a map fitted on the images of the present task seen through both. CPU.
python scripts/transport_direct_test.py <run dir> <task>     (needs transport_study_task<task>.pt of scripts/transport_study.py)"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
import torchvision
from ultralytics import YOLO
torch.set_num_threads(12)
from yolo import cone_native as cn
from yolo.data import DataManager
run, T = sys.argv[1], int(sys.argv[2])
data = DataManager(json.load(open(run + '/results.json'))['settings'])
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval()
d = torch.load(f'{run}/transport_study_task{T}.pt', weights_only=False)
cache, seen = d['cache'], data.seen(T - 1)
k = np.isin(d['ytest'], seen)
ftest, ytest = d['ftest'][k], d['ytest'][k]

@torch.no_grad()
def feats(m, items):
    store, out = {}, []
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=6, collate_fn=lambda v: v[0]):
        m(x[None])
        out.append(torch.cat([cn.pooled(store[i], [b], store[i].shape[3] / x.shape[2]) for i in cn.LAYERS], 1))
    [h.remove() for h in hooks]
    return torch.cat(out)

rng = np.random.default_rng(T)                                     # the same boxes of the present task as the study used
items = [x for x in data.task_images(T - 1)[0] if x[1]]
items = [items[i] for i in sorted(rng.choice(len(items), min(700, len(items)), replace=False))]
boxes = []
for _, b in items:
    lo, size = rng.uniform(0, .7, (4, 2)), rng.uniform(.1, .3, (4, 2))
    boxes.append(np.r_[np.array([v[1:] for v in b]), np.c_[lo, lo + size]])
it = [(p, b) for (p, _), b in zip(items, boxes)]
new = cache[-1]['new'].double()
file = f'{run}/transport_direct_task{T}.pt'
if not os.path.exists(file):
    torch.save([feats(net(t), it) for t in range(1, T)], file)
olds = torch.load(file)

def grade(m, name):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        kk = np.isin(ytest, cl)
        if kk.any():
            p = np.array(seen)[m.probabilities(ftest[kk], seen)['fused'].argmax(1)]
            out.append(round(100 * float(np.mean([(p == ytest[kk])[ytest[kk] == c].mean() for c in cl if (ytest == c).any()])), 1))
    print(f'{name:60s} {out}  all {np.mean(out):.1f}  old tasks {np.mean(out[:-1]):.1f}', flush=True)

for lam in (.01, .1, 1.):
    total = cn.ConeMemory()
    for t in range(1, T + 1):
        c = cache[t - 1]
        m = cn.ConeMemory()
        m.write(c['new'][torch.from_numpy(c['labels'] >= 0)], c['labels'][c['labels'] >= 0])
        if t < T:
            u = olds[t - 1].double()
            mu, mv, s = u.mean(0), new.mean(0), u.std(0).clamp(min=1e-6)
            a = (u - mu) / s
            A = torch.linalg.solve(a.T @ a / len(a) + lam * torch.eye(u.shape[1], dtype=u.dtype), a.T @ (new - mv) / len(a)) / s[:, None]
            m.move(A, mv - mu @ A)
        for cl in m.means:                                         # classes that come back in a later task keep their latest cones
            total.means[cl], total.rays[cl], total.weights[cl], total.counts[cl] = m.means[cl], m.rays[cl], m.weights[cl], m.counts[cl]
        total.scatter = total.scatter + m.scatter
    grade(total, f'one move from the detector of the task, ridge {lam}')
