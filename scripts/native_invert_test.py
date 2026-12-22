"""Can images made from the cones stand in for old images when the map is fitted? CPU only.   python scripts/native_invert_test.py <run dir> [steps]
Step task 1 -> task 2 of a run. Images are optimised so that the detector of task 1 gives the stored rays as box features (plus the
batch-norm statistics as a prior). The map detector 1 -> detector 2 is then fitted on: the images of task 2 (as the run), those plus the
made images, real images of task 1 (not allowed, the upper bound). Graded: naming accuracy of test boxes of the classes of task 1 / task 2."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
torch.set_num_threads(10)
from yolo import cone_native as cn
from yolo.data import DataManager

run, steps, SIZE = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300, 384
args = json.load(open(run + '/results.json'))['settings']
data, rng = DataManager(args), np.random.default_rng(0)
net = lambda t: YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().eval().requires_grad_(False)
old, new = net(1), net(2)
mem = cn.ConeMemory()
mem.__dict__.update(torch.load(f'{run}/memory_task1.pt', weights_only=False))


def features(m, x, boxes, grad=False):
    """x (n, 3, h, w), boxes (n, k, 4) pixels -> (n k, D)"""
    store = {}
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    with torch.set_grad_enabled(grad):
        m(x)
        rois = torch.cat([torch.arange(len(x)).repeat_interleave(boxes.shape[1])[:, None].float(), boxes.flatten(0, 1)], 1)
        f = torch.cat([cn.pooled(store[i], rois, store[i].shape[3] / x.shape[3]) for i in cn.LAYERS], 1)
    [h.remove() for h in hooks]
    return f


@torch.no_grad()
def feats(nets, items):
    out = [[] for _ in nets]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=4, collate_fn=lambda v: v[0]):
        for n, m in enumerate(nets):
            out[n].append(features(m, x[None], b[None]))
    return [torch.cat(v) for v in out]


def pick(items, n, extra=4):
    items = [x for x in items if x[1]]
    items = [items[i] for i in sorted(rng.choice(len(items), min(n, len(items)), replace=False))]
    boxes, labels = [], []
    for _, b in items:
        lo, size = rng.uniform(0, .7, (extra, 2)), rng.uniform(.1, .3, (extra, 2))
        boxes.append(np.r_[np.array([v[1:] for v in b]), np.c_[lo, lo + size]])
        labels += [v[0] for v in b] + [-1] * extra
    return [(p, b) for (p, _), b in zip(items, boxes)], np.array(labels)


# ---- images from the cones
classes = sorted(mem.means)
target = torch.cat([torch.from_numpy(mem.rays[c]) for c in classes]).float()
size = np.median([[b[3] - b[1], b[4] - b[2]] for _, bx in data.task_images(0)[0][:300] for b in bx], 0) * 640 / SIZE
size = np.clip(size, .2, .8)
box = torch.tensor([(.5 - size[0] / 2), (.5 - size[1] / 2), (.5 + size[0] / 2), (.5 + size[1] / 2)]).float() * SIZE
print('made images:', len(target), 'box', box.round().tolist(), flush=True)
s = mem.spread().float()
stats = []
for mod in old.modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        mod.register_forward_hook(lambda mod, a, o: stats.append((a[0].mean((0, 2, 3)) - mod.running_mean).norm() + (a[0].var((0, 2, 3)) - mod.running_var).norm()) if a[0].requires_grad else None)
w = torch.zeros(len(target), 3, SIZE, SIZE).normal_(0, .5).requires_grad_(True)
opt = torch.optim.Adam([w], .05)
for step in range(steps):
    stats.clear()
    dx, dy = np.random.randint(-16, 17, 2)
    x = torch.roll(torch.sigmoid(w), (int(dy), int(dx)), (2, 3))
    f = features(old, x, (box + torch.tensor([dx, dy, dx, dy]))[None, None].expand(len(x), 1, 4), True)
    fit = ((f - target) / s).pow(2).mean()
    prior = torch.stack(stats).mean()
    tv = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    loss = fit + .05 * prior + .5 * tv
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 25 == 0 or step == steps - 1:
        print(f'step {step}: features {float(fit):.4f}, statistics {float(prior):.3f}, cosine to the ray {float(F.cosine_similarity((f - s * 0) / s, target / s).mean()):.3f}', flush=True)
made = torch.sigmoid(w).detach()
torch.save(made.half(), f'{run}/made_task1.pt')
r = torch.rand(len(made), 4, 2) * .7
regions = torch.cat([box[None, None].expand(len(made), 1, 4), torch.cat([r, r + .1 + .2 * torch.rand(len(made), 4, 2)], 2) * SIZE], 1)
with torch.no_grad():
    mo, mn = features(old, made, regions), features(new, made, regions)

# ---- real features
it2, y2 = pick(data.task_images(1)[0], 500)
o2, n2 = feats([old, new], it2)
it1, y1 = pick(data.task_images(0)[0], 300)
o1, n1 = feats([old, new], it1)
test, ytest = pick(data.test, 600, 0)
seen = data.seen(1)
k = np.isin(ytest, seen)
ftest, ytest = feats([new], test)[0][k], ytest[k]


def fit_map(u, v, weight=None, dims=(1024,), lam=.01):
    u, v, parts, at = u.double(), v.double(), [], 0
    for d in dims:
        a, b = u[:, at:at + d], v[:, at:at + d]
        if weight is not None:                                    # weighted ridge by repeating in the normal equations
            q = weight.double()[:, None]
            mu, mv = (q * a).sum(0) / q.sum(), (q * b).sum(0) / q.sum()
            sd = ((q * (a - mu) ** 2).sum(0) / q.sum()).sqrt().clamp(min=1e-6)
            z = (a - mu) / sd
            W = torch.linalg.solve((q * z).T @ z + lam * q.sum() * torch.eye(d, dtype=z.dtype), (q * z).T @ (b - mv))
            A = W / sd[:, None]
            parts.append((A, mv - mu @ A))
        else:
            parts.append(cn.linear(a, b))
        at += d
    return torch.block_diag(*[A for A, _ in parts]), torch.cat([b for _, b in parts])


def grade(name, A, b):
    m = cn.ConeMemory()
    m.__dict__.update(torch.load(f'{run}/memory_task1.pt', weights_only=False))
    if A is not None:
        m.move(A, b)
    m.write(n2[torch.from_numpy(y2 >= 0)], y2[y2 >= 0])
    p = np.array(seen)[m.probabilities(ftest, seen)['fused'].argmax(1)]
    acc = [round(100 * float(np.mean([(p == ytest)[ytest == c].mean() for c in data.tasks[t] if (ytest == c).any()])), 1) for t in range(2)]
    print(f'{name:44s}', acc, flush=True)


SIX = (128, 128, 128, 128, 256, 256)
print('error of the made images under the new detector vs their own map: see grades. naming accuracy, classes of task 1 / task 2')
re = cn.ConeMemory(); re.write(n1[torch.from_numpy(y1 >= 0)], y1[y1 >= 0]); re.write(n2[torch.from_numpy(y2 >= 0)], y2[y2 >= 0])
p = np.array(seen)[re.probabilities(ftest, seen)['fused'].argmax(1)]
print(f"{'rebuilt (not allowed)':44s}", [round(100 * float(np.mean([(p == ytest)[ytest == c].mean() for c in data.tasks[t] if (ytest == c).any()])), 1) for t in range(2)])
for dims, tag in ((SIX, 'blocks'), ((1024,), 'all')):
    grade(f'{tag}: task 2 images (as the run)', *fit_map(o2, n2, None, dims))
    grade(f'{tag}: task 1 images (not allowed)', *fit_map(o1, n1, None, dims))
    grade(f'{tag}: made images only', *fit_map(mo, mn, None, dims))
    for share in (.2, .5, .8):
        wgt = torch.cat([torch.full((len(o2),), (1 - share) / len(o2)), torch.full((len(mo),), share / len(mo))])
        grade(f'{tag}: task 2 + made images, weight {share}', *fit_map(torch.cat([o2, mo]), torch.cat([n2, mn]), wgt, dims))
