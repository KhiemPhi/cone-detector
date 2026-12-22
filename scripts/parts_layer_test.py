"""Stage 1 of version 6 (CPU): do cone-shaped parts on the cells of a box describe it as well as the raw box features?
python scripts/parts_layer_test.py <run dir> <task>
One detector (after <task>). Cells: the 7 x 7 RoIAlign grid of layers 4, 6, 8 of every box. A part is a ray and a threshold;
activation = max(0, cosine(cell, ray) - threshold) * length of the cell. Parts are fitted without labels: every cell must be a sparse positive
mix of the rays of its active parts. Box description: maximum and mean of every part over the cells. Classes are written from training
boxes of all tasks and test boxes are named among all seen classes (so: the 'rebuilt' setting, no drift), for raw features and for parts."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics import YOLO
torch.set_num_threads(10)
from yolo import cone_native as cn
from yolo.data import DataManager

run, T = sys.argv[1], int(sys.argv[2])
data, rng = DataManager(json.load(open(run + '/results.json'))['settings']), np.random.default_rng(0)
file = f'{run}/cells_task{T}.pt'


def pick(items, n):
    items = [x for x in items if x[1]]
    items = [items[i] for i in sorted(rng.choice(len(items), min(n, len(items)), replace=False))]
    return [(p, np.array([b[1:] for b in bx])) for p, bx in items], np.array([b[0] for _, bx in items for b in bx])


@torch.no_grad()
def cells(m, items):
    store, out = {}, [[] for _ in cn.LAYERS]
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=4, collate_fn=lambda v: v[0]):
        m(x[None])
        for k, i in enumerate(cn.LAYERS):
            out[k].append(torchvision.ops.roi_align(store[i], [b], 7, store[i].shape[3] / x.shape[2], 2, True).half())
    [h.remove() for h in hooks]
    return [torch.cat(v) for v in out]


if not os.path.exists(file):
    m = YOLO(f'{run}/runs/task{T}/weights/last.pt').model.float().eval()
    tr = [pick(data.task_images(t)[0], 200) for t in range(T)]
    te = pick(data.test, 600)
    torch.save(dict(train=cells(m, sum([a for a, _ in tr], [])), ytrain=np.concatenate([y for _, y in tr]), test=cells(m, te[0]), ytest=te[1]), file)
d = torch.load(file, weights_only=False)
seen = data.seen(T - 1)
k = np.isin(d['ytest'], seen)
ytest, ytrain = d['ytest'][k], d['ytrain']
test, train = [v[torch.from_numpy(k)].float() for v in d['test']], [v.float() for v in d['train']]


def name(ftr, fte, tag):
    m = cn.ConeMemory(); m.write(ftr, ytrain)
    p = np.array(seen)[m.probabilities(fte, seen)['fused'].argmax(1)]
    out = [round(100 * float(np.mean([(p == ytest)[ytest == c].mean() for c in data.tasks[t] if (ytest == c).any()])), 1) for t in range(T)]
    print(f'{tag:46s}', out, round(float(np.mean(out)), 1), flush=True)


raw = lambda g: torch.cat([torch.cat([v.mean((2, 3)), v.amax((2, 3))], 1) for v in g], 1)
name(raw(train), raw(test), 'raw box features (1024)')


class Parts(torch.nn.Module):
    def __init__(self, c, p):
        super().__init__()
        self.rays, self.threshold = torch.nn.Parameter(torch.randn(p, c) * .1), torch.nn.Parameter(torch.full((p,), .1))

    def forward(self, x):                                         # (n, c) cells -> (n, p) activations
        return F.relu(F.normalize(x, dim=1) @ F.normalize(self.rays, dim=1).T - self.threshold) * x.norm(dim=1, keepdim=True)

    def rebuild(self, a):
        return a @ F.normalize(self.rays, dim=1)


def fit(x, p, sparse, steps=1500):
    """x (n, c) cells, standardised by one scale per layer so that lengths keep their meaning"""
    torch.manual_seed(0)
    m = Parts(x.shape[1], p)
    with torch.no_grad():
        m.rays.copy_(x[torch.randperm(len(x))[:p]] + 1e-3)            # start on cells
    opt = torch.optim.Adam(m.parameters(), .01)
    for s in range(steps):
        q = x[torch.randint(len(x), (4096,))]
        a = m(q)
        loss = (m.rebuild(a) - q).pow(2).sum(1).mean() / q.pow(2).sum(1).mean() + sparse * a.abs().sum(1).mean() / q.norm(dim=1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        a = m(x[:20000])
        print(f'    {p} parts, sparsity {sparse}: cells rebuilt {100 * (1 - float((m.rebuild(a) - x[:20000]).pow(2).sum() / x[:20000].pow(2).sum())):.1f}%, active parts per cell {float((a > 0).float().sum(1).mean()):.1f}, parts never active {int((a.sum(0) == 0).sum())}', flush=True)
    return m


def describe(models, g, scales):
    out = []
    with torch.no_grad():
        for m, v, s in zip(models, g, scales):
            n, c = v.shape[:2]
            a = torch.cat([m(q) for q in (v.permute(0, 2, 3, 1).reshape(-1, c) / s).split(50000)]).view(n, 49, -1)
            out += [a.mean(1), a.amax(1)]
    return torch.cat(out, 1)


flat = [v.permute(0, 2, 3, 1).reshape(-1, v.shape[1]) for v in train]
for tag, centre, per_channel in (('one scale per layer (first try)', False, False), ('scale per channel', False, True), ('centred, scale per channel', True, True)):
    shift = [v.mean(0) if centre else torch.zeros(v.shape[1]) for v in flat]
    scales = [(v - m).std(0).clamp(min=1e-6) * v.shape[1] ** .5 if per_channel else torch.full((v.shape[1],), float(v.norm(dim=1).mean())) for v, m in zip(flat, shift)]
    for sizes in ((64, 64, 128),) if not centre else ((32, 32, 64), (64, 64, 128), (128, 128, 256)):
        print(f'{tag}: parts {sizes}')
        models = [fit((v - m) / s, p, .02) for v, m, s, p in zip(flat, shift, scales, sizes)]
        g = lambda grids: [(v - m[:, None, None]) / s[:, None, None] for v, m, s in zip(grids, shift, scales)]
        name(describe(models, g(train), [1.] * 3), describe(models, g(test), [1.] * 3), f'  parts, box description ({2 * sum(sizes)})')
