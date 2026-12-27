"""Upper limits on the last detector, all tasks at once, whole scenes held out: how well can names be read beside it, and from what?
python scripts/side_probe.py <cache dir> <reader> [steps]    reader: fixed (no training: box average, neck point, neck 5x5 mean, and pairs) | conv | mlpbox | mlpall"""
import sys, os, re, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0] = ['.', 'scripts']
from side_head import Data, run_patches, CH
from yolo.cone_head import ConeHead
from yolo.cone_native import ConeMemory
from yolo.data import DataManager
where, kind, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3000
torch.manual_seed(0); d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); c = torch.load(f'{where}/task10.pt', map_location='cpu', mmap=True)
def some(items, n, seed): items = [x for x in items if x[1]]; return [items[i] for i in np.sort(np.random.default_rng(seed).permutation(len(items))[:n])]
items = sum([some(d.task_images(i)[0], 500, i) for i in range(10)], []); y = c['all_y']; n = len(y) // 2
from PIL import Image
def cached_order(items):
    """side_cache.py groups each batch of 16 by picture shape"""
    out = []
    for i in range(0, len(items), 16):
        part = [(x, (3, *((round(h * 640 / w) + 31) // 32 * 32, 640))) for x in items[i:i + 16] for w, h in [Image.open(x[0]).size]]; shapes = {s for _, s in part}
        out += [x for g in shapes for x, s in part if s == g]
    return out
items = cached_order(items)
assert [v[0] for _, b in items for v in b] == y[:n].tolist() == y[n:].tolist()
scene = np.array([int(re.search(r'color_(\d+)_', os.path.basename(p)).group(1)) for p, b in items for _ in b]); held = np.isin(scene, np.random.default_rng(0).permutation(np.unique(scene))[:len(np.unique(scene)) // 5])
data = Data(c['all'], y); Y = y.numpy()[:n]; train = np.r_[~held, ~held]; known = np.isin(Y, np.unique(Y[~held])); test = held & known
print(f'{held.mean():.2f} of boxes in held-out scenes, {len(np.unique(Y[test]))} classes there', flush=True)
def grade(name, f, prob=None):
    m = ConeMemory(); w = ~held; f = f[:n].double(); m.write(f[torch.from_numpy(w)], Y[w]); cl = sorted(m.means); p = np.log(m.probabilities(f[torch.from_numpy(test)], cl)['fused'] + 1e-12)
    ok = lambda p: 100 * (np.array(cl)[p.argmax(1)] == Y[test]).mean(); print(f'{kind} {name}: {ok(p):.1f}' + (f', with box average {ok(p + prob):.1f}' if prob is not None else ''), flush=True); return p
base = grade('box average', data.box)
def raw(k, mean=False):
    lv, m = data.take(k); out = torch.zeros(m, sum(CH), device='cuda'); s = 0
    for ch, (p, own) in zip(CH, lv): out[own, s:s + ch] = p.float().mean((2, 3)) if mean else p[:, :, 2, 2].float(); s += ch
    w = data.weight[k]; return (out.view(len(k), 3, -1) * (w / w.sum(1, keepdim=True))[..., None]).sum(1)
every = lambda fn: torch.cat([fn(k).cpu() for k in torch.arange(n, device='cuda').split(2048)])
if kind == 'fixed':
    with torch.no_grad(): a, b = every(raw), every(lambda k: raw(k, True))
    grade('neck point', a, base); grade('neck 5x5 mean', b, base); grade('neck point beside box average', torch.cat([a, data.box[:n]], 1)); sys.exit()
class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.conv = ConeHead(CH, 128) if kind != 'mlpbox' else None; size = 1024 * (kind != 'conv') + 128 * (kind != 'mlpbox')
        self.out = nn.Identity() if kind == 'conv' else nn.Sequential(nn.BatchNorm1d(size), nn.Dropout(.2), nn.Linear(size, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(.2), nn.Linear(512, 128))
    def forward(self, k):
        parts = []
        if self.conv is not None: f = run_patches(self.conv, *data.take(k)).view(len(k), 3, -1); w = data.weight[k]; parts.append((f * (w / w.sum(1, keepdim=True))[..., None]).sum(1))
        if kind != 'conv': parts.append(box[k])
        return self.out(torch.cat(parts, 1))
box = data.box.cuda(); net, last, clock = Net().cuda(), nn.Linear(128, 200).cuda(), time.time()
opt = torch.optim.AdamW([*net.parameters(), *last.parameters()], 2e-3, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps); rows = torch.from_numpy(train.nonzero()[0]).cuda()
p = 1 / torch.bincount(data.y[rows], minlength=200).float()[data.y[rows]].sqrt()
for s in range(steps):
    k = rows[torch.multinomial(p, 768, replacement=True)]; loss = F.cross_entropy(last(net(k)), data.y[k], label_smoothing=.1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
net.eval()
with torch.no_grad(): f = every(net); q = last(f.cuda()).argmax(1).cpu().numpy()
print(f'{kind}: loss {float(loss):.2f}, own classifier on training scenes {100 * (q == Y)[~held].mean():.1f}, held-out scenes {100 * (q == Y)[test].mean():.1f}, {time.time() - clock:.0f} s'); grade('cones on it', f, base)
