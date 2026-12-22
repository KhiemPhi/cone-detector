"""Ways to fit the transport of the cones, graded over a whole stream. CPU only.   python scripts/transport_study.py <run dir> <task>
The run's detectors are kept. For each way the cones are written at task 1 and moved again, step by step, to <task>; then labelled
test boxes are named with the features of the last detector. Every fit sees only the images of the new task through the previous and
the present detector (no stored images; the made images of the run are not used here, so 'as the run' is the run's map without them).
Yardsticks: not moved, and cones rewritten from real images of every task with the last detector (not allowed)."""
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
args = json.load(open(run + '/results.json'))['settings']
data = DataManager(args)
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval()
file = f'{run}/transport_study_task{T}.pt'
DIMS = [128, 128, 256]


@torch.no_grad()
def feats(nets, items, cells=False):
    """box features per net; with `cells` also the sums for a map between the cells of the first net and the second, per layer"""
    stores, out, hooks = [{} for _ in nets], [[] for _ in nets], []
    for s, m in zip(stores, nets):
        hooks += [m.model[i].register_forward_hook(lambda _, a, o, i=i, s=s: s.__setitem__(i, o)) for i in cn.LAYERS]
    stats = [dict(n=0, u=0., v=0., uu=0., uv=0.) for _ in cn.LAYERS]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=6, collate_fn=lambda v: v[0]):
        grids = []
        for s, m, o in zip(stores, nets, out):
            m(x[None])
            g = [torchvision.ops.roi_align(s[i].float(), [b], 7, s[i].shape[3] / x.shape[2], 2, True) for i in cn.LAYERS]
            o.append(torch.cat([v for r in g for v in (r.mean((2, 3)), r.amax((2, 3)))], 1))
            grids.append([r.permute(0, 2, 3, 1).reshape(-1, r.shape[1]).double() for r in g])
        if cells:
            for st, u, v in zip(stats, grids[1], grids[0]):           # u: previous detector, v: present
                st['n'] += len(u); st['u'] += u.sum(0); st['v'] += v.sum(0); st['uu'] += u.T @ u; st['uv'] += u.T @ v
    [h.remove() for h in hooks]
    return [torch.cat(o) for o in out], stats


if not os.path.exists(file):
    cache, previous = [], None
    for t in range(1, T + 1):
        rng = np.random.default_rng(t)
        items = [x for x in data.task_images(t - 1)[0] if x[1]]
        items = [items[i] for i in sorted(rng.choice(len(items), min(700, len(items)), replace=False))]
        boxes, labels = [], []
        for _, b in items:
            lo, size = rng.uniform(0, .7, (4, 2)), rng.uniform(.1, .3, (4, 2))
            boxes.append(np.r_[np.array([v[1:] for v in b]), np.c_[lo, lo + size]])
            labels += [v[0] for v in b] + [-1] * 4
        it, now = [(p, b) for (p, _), b in zip(items, boxes)], net(t)
        f, stats = feats([now] + ([previous] if previous else []), it, previous is not None)
        cache.append(dict(labels=np.array(labels), new=f[0], old=f[1] if previous else None, cells=stats if previous else None))
        previous = now
        print('task', t, 'collected', flush=True)
    rng = np.random.default_rng(0)
    test = [x for x in data.test if x[1]]
    test = [test[i] for i in sorted(rng.choice(len(test), min(900, len(test)), replace=False))]
    ytest = np.array([b[0] for _, bx in test for b in bx])
    ftest = feats([previous], [(p, np.array([b[1:] for b in bx])) for p, bx in test])[0][0]
    rebuilt = cn.ConeMemory()
    for t in range(T):
        items = [x for x in data.task_images(t)[0] if x[1]]
        items = [items[i] for i in sorted(rng.choice(len(items), min(300, len(items)), replace=False))]
        rebuilt.write(feats([previous], [(p, np.array([b[1:] for b in bx])) for p, bx in items])[0][0], np.array([b[0] for _, bx in items for b in bx]))
    torch.save(dict(cache=cache, ftest=ftest, ytest=ytest, rebuilt=rebuilt.__dict__), file)
d = torch.load(file, weights_only=False)
cache, ftest, ytest, seen = d['cache'], d['ftest'], d['ytest'], data.seen(T - 1)
k = np.isin(ytest, seen)
ftest, ytest = ftest[k], ytest[k]


def ridge(u, v, lam=.01, w=None, base=None):
    """x -> x A + b; `base` (A0, b0): only the correction to that map is shrunk"""
    w = torch.ones(len(u), dtype=u.dtype) if w is None else w.to(u.dtype)
    w = (w / w.sum())[:, None]
    if base is not None:
        v = v - (u @ base[0] + base[1])
    mu, mv = (w * u).sum(0), (w * v).sum(0)
    s = (w * (u - mu) ** 2).sum(0).sqrt().clamp(min=1e-6)
    a = (u - mu) / s
    A = torch.linalg.solve((w * a).T @ a + lam * torch.eye(u.shape[1], dtype=u.dtype), (w * a).T @ (v - mv)) / s[:, None]
    b = mv - mu @ A
    return (A, b) if base is None else (base[0] + A, base[1] + b)


def gains(u, v, w=None):
    w = torch.ones(len(u), dtype=u.dtype) if w is None else w.to(u.dtype)
    w = (w / w.sum())[:, None]
    mu, mv = (w * u).sum(0), (w * v).sum(0)
    g = ((w * (u - mu) * (v - mv)).sum(0) / (w * (u - mu) ** 2).sum(0).clamp(min=1e-9)).clamp(.25, 4.)
    return torch.diag(g), mv - mu * g


def near(m, u):
    """weight of every fitting box by how close it lies to the stored cones (the map has to be right where the cones are)"""
    s = m.spread()
    M = torch.stack(list(m.means.values())) / s
    q = u / s
    d = torch.cdist(q, M).min(1).values ** 2
    return 1 / (1 + (d / d.median()) ** 2)


def cell_map(stats, lam=.01):
    out = []
    for st in stats:
        n, mu, mv = st['n'], st['u'] / st['n'], st['v'] / st['n']
        C, X = st['uu'] / n - torch.outer(mu, mu), st['uv'] / n - torch.outer(mu, mv)
        A = torch.linalg.solve(C + lam * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype), X)
        out.append((A, mv - mu @ A))
    return out


def blocks(maps):
    """maps per layer -> one map on [mean | max] per layer"""
    return torch.block_diag(*[A for A, _ in maps for _ in range(2)]), torch.cat([b for _, b in maps for _ in range(2)])


def way(name):
    def fit(m, c):
        u, v = c['old'].double(), c['new'].double()
        if name == 'as the run: one ridge map .01':
            return ridge(u, v)
        if name.startswith('one ridge map '):
            return ridge(u, v, float(name.split()[-1]))
        if name == 'gain and offset per channel':
            return gains(u, v)
        if name.startswith('gain and offset, ridge correction '):
            return ridge(u, v, float(name.split()[-1]), base=gains(u, v))
        if name == 'ridge .01, boxes near the cones count more':
            return ridge(u, v, .01, near(m, u))
        if name == 'gain + correction 1, boxes near the cones count more':
            w = near(m, u)
            return ridge(u, v, 1., w, gains(u, v, w))
        if name.startswith('map between cells, per layer '):
            return blocks(cell_map(c['cells'], float(name.split()[-1])))
        if name == 'cells for the means, boxes for the maxima':
            A, b = blocks(cell_map(c['cells']))
            A2, b2 = ridge(u, v)
            keep = torch.cat([torch.ones(dm, dtype=torch.bool) if i % 2 == 0 else torch.zeros(dm, dtype=torch.bool) for i, dm in enumerate([x for x in DIMS for _ in range(2)])])
            A = A.clone(); A[:, ~keep] = 0
            # maxima: from the box map restricted to the maxima (inputs and outputs), fitted again on them alone
            A3, b3 = ridge(u[:, ~keep], v[:, ~keep])
            idx = (~keep).nonzero()[:, 0]
            A[idx[:, None], idx] = A3
            b = b.clone(); b[~keep] = b3
            return A, b
        if name == 'cell map, then ridge correction 1 on boxes':
            return ridge(u, v, 1., base=blocks(cell_map(c['cells'])))
    return fit


def local(m, c, base, kn=50):
    """after the common map: every class is shifted by what the map leaves over on the new boxes that lie nearest to it"""
    u, v = c['old'].double(), c['new'].double()
    res = v - (u @ base[0] + base[1])
    s = m.spread()
    shifts = {}
    for cl, mean in m.means.items():
        d = ((u - mean) / s).pow(2).sum(1)
        idx = d.topk(kn, largest=False).indices
        shifts[cl] = res[idx].mean(0)
    return shifts


def grade(m):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        kk = np.isin(ytest, cl)
        if kk.any():
            p = np.array(seen)[m.probabilities(ftest[kk], seen)['fused'].argmax(1)]
            out.append(round(100 * float(np.mean([(p == ytest[kk])[ytest[kk] == c].mean() for c in cl if (ytest == c).any()])), 1))
    return f'{out}  all {np.mean(out):.1f}  old tasks {np.mean(out[:-1]):.1f}'


NAMES = ['as the run: one ridge map .01', 'one ridge map .001', 'one ridge map .1', 'one ridge map 1', 'gain and offset per channel',
         'gain and offset, ridge correction .1', 'gain and offset, ridge correction 1', 'gain and offset, ridge correction 10',
         'ridge .01, boxes near the cones count more', 'gain + correction 1, boxes near the cones count more',
         'map between cells, per layer .01', 'map between cells, per layer .1', 'cells for the means, boxes for the maxima', 'cell map, then ridge correction 1 on boxes']
m = cn.ConeMemory()
for c in cache:
    m.write(c['new'][torch.from_numpy(c['labels'] >= 0)], c['labels'][c['labels'] >= 0])
print(f"{'not moved':58s}", grade(m), flush=True)
for name in NAMES + ['LOCAL: one ridge map .1 + shift per class', 'LOCAL: one ridge map 1 + shift per class']:
    m, fit = cn.ConeMemory(), way(name.replace('LOCAL: ', '').replace(' + shift per class', ''))
    for c in cache:
        y = c['labels']
        if c['old'] is not None:
            A, b = fit(m, c)
            shifts = local(m, c, (A, b)) if name.startswith('LOCAL') else None
            m.move(A, b)
            if shifts:
                for cl, sft in shifts.items():
                    m.means[cl] = m.means[cl] + sft
                    m.rays[cl] = m.rays[cl] + sft.numpy()
        m.write(c['new'][torch.from_numpy(y >= 0)], y[y >= 0])
    print(f'{name:58s}', grade(m), flush=True)
r = cn.ConeMemory(); r.__dict__.update(d['rebuilt'])
print(f"{'rewritten from real images of every task (not allowed)':58s}", grade(r))
