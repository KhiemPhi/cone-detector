"""Same 640 picture, finer reading: the head on a 14 x 14 grid and on an earlier, sharper layer. All tasks at once, later frames held out. python scripts/surgery_fine.py"""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path[:0] = ['.', 'scripts']; os.environ['PROTOCOL'] = 'instrument28_inc7_timesplit,instrument28,inc7'
from ultralytics import YOLO
from cell_cache import data, some, mark_late, scene_of
from yolo.cone_native import Boxes, ConeMemory
d = data(); [mark_late(d.task_images(t)[0]) for t in range(7)]; items = [x for t in range(7) for x in some(d.task_images(t)[0], 4000, t)]; y = np.array([v[0] for _, b in items for v in b]); late = np.array([scene_of(p) == 1 for p, b in items for _ in b]); L = (2, 4, 6, 10); G = 14
net = YOLO('logs/yolo26n/instrument28/inc7/timesplit_cone_native_anchor5/seed0/runs/task7/weights/last.pt').model.float().cuda().eval(); store = {}; [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in L]; out = {i: [] for i in L}; size = []
with torch.no_grad():
    for x, b in torch.utils.data.DataLoader(Boxes([(p, np.array([v[1:] for v in b])) for p, b in items], 640), 1, num_workers=10, collate_fn=lambda v: v[0]):
        net(x[None].cuda()); size.append(b[:, 2:] - b[:, :2]); [out[i].append(torchvision.ops.roi_align(store[i].float(), [b.float().cuda()], G, store[i].shape[3] / x.shape[2], 2, True).half()) for i in L]
out = {i: torch.cat(v) for i, v in out.items()}; print('channels', {i: v.shape[1] for i, v in out.items()}, 'tool box in pixels, median', torch.cat(size).median(0).values.tolist(), flush=True)
Y, rows = torch.from_numpy(y).cuda(), torch.from_numpy((~late).nonzero()[0]).cuda()
class Head(nn.Module):
    def __init__(self, C, g, looks=2, inner=192):
        super().__init__(); self.norm, self.inside, self.place, self.look = nn.BatchNorm2d(C), nn.Conv2d(C, inner, 1), nn.Parameter(torch.zeros(1, inner, g, g)), nn.Conv2d(inner, looks, 1); n = 2 * C + looks * inner
        self.out = nn.Sequential(nn.BatchNorm1d(n), nn.Dropout(.2), nn.Linear(n, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(.2), nn.Linear(512, 128))
    def forward(self, c): v = F.silu(self.inside(self.norm(c)) + self.place); return self.out(torch.cat([c.mean((2, 3)), c.amax((2, 3)), torch.einsum('ncx,nhx->nhc', v.flatten(2), self.look(v).flatten(2).softmax(2)).flatten(1)], 1))
def cones(f):
    m = ConeMemory(); f = f.double().cpu(); m.write(f[torch.from_numpy(~late)], y[~late]); cl = np.array(sorted(m.means)); return 100 * (cl[m.probabilities(f[torch.from_numpy(late)], list(cl))['fused'].argmax(1)] == y[late]).mean()
for name, layers, g, looks in (('7x7, layers now', (4, 6, 10), 7, 2), ('14x14, layers now', (4, 6, 10), 14, 2), ('7x7 + sharper layer', L, 7, 2), ('14x14 + sharper layer', L, 14, 2), ('14x14 + sharper layer, 8 looks', L, 14, 8), ('7x7, 8 looks', (4, 6, 10), 7, 8)):
    X = torch.cat([out[i] for i in layers], 1); X = F.avg_pool2d(X.float(), 2).half() if g == 7 else X; r = []
    for seed in range(4):
        torch.manual_seed(seed); h, last = Head(X.shape[1], g, looks).cuda(), nn.Linear(128, 28).cuda(); opt = torch.optim.AdamW([*h.parameters(), *last.parameters()], 2e-3, weight_decay=.05); S = 800; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, S)
        for _ in range(S):
            k = rows[torch.randint(len(rows), (256,), device='cuda')]; x = X[k].float(); x = torch.where(torch.rand(256, 1, 1, 1, device='cuda') < .5, x.flip(3), x); loss = F.cross_entropy(last(h(x)), Y[k], label_smoothing=.1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        h.eval()
        with torch.no_grad(): r.append(cones(torch.cat([h(c.float()) for c in X.split(512)])))
    print(f'{name:32s} {np.mean(r):.1f} +- {np.std(r, ddof=1):.1f}   {np.round(r, 1).tolist()}', flush=True)
