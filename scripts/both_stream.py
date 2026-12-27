"""GC6D: the stream replayed on trained detectors with a cone head: cones written and moved with the images of the current task only,
for the head's feature, the box average, and both side by side (one joint map).   python scripts/both_stream.py <run dir> <T> [images per task] [test images]"""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo.cone_native import ConeMemory, box_features, linear
from yolo.data import DataManager
run, T = sys.argv[1], int(sys.argv[2]); nr, nt = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (700, 450)
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); g = np.random.default_rng(0)
def net(t): return YOLO(f'{run}/runs/task{t + 1}/weights/last.pt').model.float().cuda().eval()
def feats(n, items):
    a = box_features([n], items, 640, 6)[0]; c = n.model[-1].cone; del n.model[-1].cone; b = box_features([n], items, 640, 6)[0]; n.model[-1].cone = c
    return dict(head=a, box=b, both=torch.cat([a, b], 1))
M = {k: ConeMemory() for k in ('head', 'box', 'both')}
for t in range(T):
    tr = [x for x in d.task_images(t)[0] if x[1]]; tr = [tr[i] for i in g.permutation(len(tr))[:nr]]; items, y = [], []
    for p, b in tr:
        lo, size = g.uniform(0, .7, (4, 2)), g.uniform(.1, .3, (4, 2)); items.append((p, np.r_[np.array([v[1:] for v in b]), np.c_[lo, lo + size]])); y += [v[0] for v in b] + [-1] * 4
    y = np.array(y); new = feats(net(t), items)
    if t:
        old = feats(net(t - 1), items)
        for k, m in M.items():
            A, b = linear(old[k].double(), new[k].double()); m.move(A, b)
            e = ((old[k].double() @ A + b - new[k]).pow(2).mean(0) / new[k].double().var(0).clamp(min=1e-8)); print(f'task {t + 1} {k}: map error {e.mean():.3f}' + (f' (head part {e[:128].mean():.3f})' if k == 'both' else ''))
    for k, m in M.items(): m.write(new[k][torch.from_numpy(y >= 0)], y[y >= 0])
    task = {c: i for i in range(t + 1) for c in d.tasks[i]}; te = [d.test[i] for i in np.random.default_rng(1).permutation(len(d.test))[:nt]]
    te = [(p, [v for v in b if v[0] in task]) for p, b in te]; te = [x for x in te if x[1]]; z = np.array([v[0] for _, b in te for v in b]); of = np.array([task[c] for c in z])
    q = feats(net(t), [(p, np.array([v[1:] for v in b])) for p, b in te])
    for k, m in M.items():
        cl = np.array(sorted(m.means)); ok = cl[m.probabilities(q[k], list(cl))['fused'].argmax(1)] == z
        print(f'after task {t + 1} {k:5s} right {100*ok.mean():.1f} %   by task ' + '  '.join(f'{100*ok[of == i].mean():.0f}' for i in range(t + 1)), flush=True)
