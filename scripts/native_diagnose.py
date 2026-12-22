"""Why does the cone-native detector lose old classes? CPU only.   python scripts/native_diagnose.py <run dir> <task>
Naming accuracy (mean per class, labelled test boxes, classes seen so far), per task the classes came from:
  moved    the stored cones as the run has them after <task>      rebuilt  cones written again from training boxes of all tasks so far (not allowed)
  at home  for each earlier task t: the cones and detector as they were right after task t, among the classes seen then
"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
import torchvision
from ultralytics import YOLO
torch.set_num_threads(10)
from yolo import cone_native as cn
from yolo.data import DataManager

run, T = sys.argv[1], int(sys.argv[2])
args = json.load(open(run + '/results.json'))['settings']
data, rng = DataManager(args), np.random.default_rng(0)
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval()


@torch.no_grad()
def feats(m, items):
    store, out = {}, []
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=6, collate_fn=lambda v: v[0]):
        m(x[None])
        out.append(torch.cat([torchvision.ops.roi_align(store[i], [b], 7, store[i].shape[3] / x.shape[2], 2, True).mean((2, 3)) for i in cn.LAYERS], 1))
    [h.remove() for h in hooks]
    return torch.cat(out)


def pick(items, n):
    items = [x for x in items if x[1]]
    items = [items[i] for i in sorted(rng.choice(len(items), min(n, len(items)), replace=False))]
    return [(p, np.array([b[1:] for b in bx])) for p, bx in items], np.array([b[0] for _, bx in items for b in bx])


def memory(t):
    m = cn.ConeMemory()
    m.__dict__.update(torch.load(f'{run}/memory_task{t}.pt', weights_only=False))
    return m


def accuracy(m, f, y, seen):
    p = m.probabilities(f, seen)
    return {k: [round(100 * float(np.mean([(np.array(seen)[v.argmax(1)] == y)[y == c].mean() for c in data.tasks[t] if (y == c).any()])), 1) for t in range(T) if any((y == c).any() for c in data.tasks[t])] for k, v in p.items() if k != 'cones'}


test, ytest = pick(data.test, 500)
now = net(T)
ftest, seen = feats(now, test), data.seen(T - 1)
k = np.isin(ytest, seen)
print('tasks of the classes:', [t + 1 for t in range(T)])
print('moved  ', accuracy(memory(T), ftest[k], ytest[k], seen))
re = cn.ConeMemory()
for t in range(T):
    it, y = pick(data.task_images(t)[0], 400)
    re.write(feats(now, it), y)
print('rebuilt', accuracy(re, ftest[k], ytest[k], seen))
for t in range(1, T):
    s = data.seen(t - 1)
    k = np.isin(ytest, s)
    print(f'at home, right after task {t}:', accuracy(memory(t), feats(net(t), test)[k], ytest[k], s))
