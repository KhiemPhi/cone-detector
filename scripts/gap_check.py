"""Where naming fails: true test boxes named by the stored (moved) cones and by cones written afresh with the final detector.
    CUDA_VISIBLE_DEVICES=1 python scripts/gap_check.py <run dir> <protocol> <dataset> <split> [test images] [train images]"""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo.cone_native import ConeMemory, box_features
from yolo.data import DataManager
run, path, name, split = sys.argv[1:5]
nt, nr = (int(v) for v in sys.argv[5:7]) if len(sys.argv) > 6 else (400, 1500)
d = DataManager(dict(data_path=path, dataset=name, split=split)); T = d.nb_tasks; g = np.random.default_rng(0)
pick = lambda x, n: [x[i] for i in g.permutation(len(x))[:n]]
split_ = lambda items: ([(p, np.array([v[1:] for v in b])) for p, b in items], np.array([v[0] for _, b in items for v in b]))
net = YOLO(f'{run}/runs/task{T}/weights/last.pt').model.float().cuda().eval()
stored = ConeMemory(); stored.__dict__.update(torch.load(f'{run}/memory_task{T}.pt', weights_only=False))
sets = dict(test=split_(pick([x for x in d.test if x[1]], nt)),
            held=split_(pick([x for t in range(T) for x in d.task_images(t)[1] if x[1]], nt)),
            train=split_([x for t in range(T) for x in pick([x for x in d.task_images(t)[0] if x[1]], nr // T)]))
f = {k: box_features([net], v[0], 640, workers=5)[0] for k, v in sets.items()}
fresh = ConeMemory(); fresh.write(f['train'], sets['train'][1])
cl = sorted(set(stored.means) & set(fresh.means))
acc = {}
for k in ('test', 'held'):
    y = sets[k][1]; m = np.isin(y, cl)
    for label, mem in (('stored cones', stored), ('fresh cones', fresh)):
        p = mem.probabilities(f[k], cl)['fused']; o = np.argsort(-p, 1)
        ok = np.array(cl)[o[:, 0]] == y; acc[k, label] = ok
        print(f'{k:5s} {label:13s} right {100*ok[m].mean():.1f} %   right within first 5 guesses {100*(np.array(cl)[o[:, :5]] == y[:, None]).any(1)[m].mean():.1f} %   ({m.sum()} boxes)')
b = np.concatenate([v for _, v in sets['test'][0]]); y = sets['test'][1]
side = np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) * 640
q = np.quantile(side, [0, .25, .5, .75, 1])
print('test, by box size (stored / fresh):', '  '.join(f'{q[i]:.0f}-{q[i+1]:.0f} px: {100*acc["test","stored cones"][s].mean():.0f}/{100*acc["test","fresh cones"][s].mean():.0f}' for i in range(4) for s in [(side >= q[i]) & (side <= q[i + 1])]))
at, inside = 0, []
for _, v in sets['test'][0]:                      # share of a box that other boxes cover
    grid = np.linspace(.05, .95, 10); px = v[:, None, :1] + grid[None, :, None] * (v[:, 2:3] - v[:, :1])[:, None]; py = v[:, None, 1:2] + grid[None, :, None] * (v[:, 3:4] - v[:, 1:2])[:, None]
    for i in range(len(v)):
        X, Y = np.meshgrid(px[i, :, 0], py[i, :, 0]); o = np.delete(v, i, 0)
        c = ((X[..., None] > o[:, 0]) & (X[..., None] < o[:, 2]) & (Y[..., None] > o[:, 1]) & (Y[..., None] < o[:, 3])).any(-1) if len(o) else np.zeros_like(X, bool)
        inside.append(c.mean())
inside = np.array(inside)
print('test, by share overlapped by other boxes:', '  '.join(f'{int(100*lo)}-{int(100*hi)} %: {100*acc["test","stored cones"][s].mean():.0f} ({s.sum()})' for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01)) for s in [(inside >= lo) & (inside < hi)]))
