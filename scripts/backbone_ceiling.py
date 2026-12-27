"""How well can the YOLO26n backbone name the surgical tools at best? Backbone and cell head trained end to end, names only, all 28 classes at once.
python scripts/backbone_ceiling.py <start: a .pt> <late|test> [epochs] [seed]    late: trained on the first 3/4 of each training clip, graded on the rest; test: all training frames, graded on the test set (diagnosis)"""
import sys, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path[:0] = ['.', 'scripts']; os.environ['PROTOCOL'] = 'instrument28_inc7_timesplit,instrument28,inc7'
from ultralytics import YOLO
from cell_cache import data, some, mark_late, scene_of
from yolo.cone_native import Boxes, ConeMemory
start, mode, E, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40, int(sys.argv[4]) if len(sys.argv) > 4 else 0; torch.manual_seed(seed); torch.backends.cudnn.benchmark = True
d = data(); [mark_late(d.task_images(t)[0]) for t in range(7)]; tr = [x for t in range(7) for x in some(d.task_images(t)[0], 4000, t)]
if mode == 'late': tr, te = [x for x in tr if not scene_of(x[0])], [x for x in tr if scene_of(x[0])]
else: te = [x for x in d.test if x[1]]
def load(items):
    X, R, Y = [], [], []
    for i, (x, b) in enumerate(torch.utils.data.DataLoader(Boxes([(p, np.array([v[1:] for v in b])) for p, b in items], 640), None, num_workers=8)): X.append((x * 255).byte()); R += [torch.cat([torch.tensor([float(i)]), r.float()]) for r in b]; Y += [v[0] for v in items[i][1]]
    H, W = max(x.shape[1] for x in X), max(x.shape[2] for x in X); return torch.stack([F.pad(x, (0, W - x.shape[2], 0, H - x.shape[1]), value=114) for x in X]).cuda(), torch.stack(R).cuda(), torch.tensor(Y).cuda()
A, Ra, Ya = load(tr); B, Rb, Yb = load(te); print(start.split('/')[-4:], mode, 'pictures', tuple(A.shape), len(te), flush=True)
layers = nn.ModuleList(list(YOLO(start).model.float().model)[:9]).cuda()
for q in layers.parameters(): q.requires_grad_(True)
def width():
    x, w = torch.zeros(1, 3, 64, 64).cuda(), 0
    for i, m in enumerate(layers.eval()): x = m(x); w += x.shape[1] * (i in (4, 6, 8))
    layers.train(); return w
with torch.no_grad(): WIDTH = width()
print('channels', WIDTH, 'backbone weights %.1f M' % (sum(q.numel() for q in layers.parameters()) / 1e6))
class Net(nn.Module):
    def __init__(self): super().__init__(); from cell_probe import CellHead; self.b, self.h, self.last = layers, CellHead('attn'), nn.Linear(128, 28); self.fit = nn.Identity() if WIDTH == 512 else nn.Conv2d(WIDTH, 512, 1)
    def forward(self, x, rois):
        c = []
        for i, m in enumerate(self.b):
            x = m(x)
            if i in (4, 6, 8): c.append(torchvision.ops.roi_align(x.float(), rois, 7, x.shape[3] / W, 2, True))
        return self.h(self.fit(torch.cat(c, 1)))
W = A.shape[3]; net = Net().cuda(); opt = torch.optim.AdamW([dict(params=net.b.parameters(), lr=5e-4), dict(params=[*net.h.parameters(), *net.fit.parameters(), *net.last.parameters()], lr=2e-3)], weight_decay=.05); n = len(Ya); S = E * n // 32; sched = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-4, 2e-3], S, pct_start=.1); clock = time.time(); import copy; avg = copy.deepcopy(net).eval()
for s in range(S):
    k = torch.randint(n, (32,), device='cuda'); r = Ra[k]; x = A[r[:, 0].long()].float() / 255; H = x.shape[2]
    a, z, fl = (torch.rand(32, device='cuda') - .5) * 2 * np.pi * .5, torch.exp((torch.rand(32, device='cuda') - .5) * .8), torch.where(torch.rand(32, device='cuda') < .5, -1., 1.); cx, cy = (r[:, 1] + r[:, 3]) / 2, (r[:, 2] + r[:, 4]) / 2      # turned by up to 90 degrees, scaled, mirrored about the tool
    c, i = torch.cos(a) / z, torch.sin(a) / z; g = torch.stack(torch.meshgrid(torch.arange(H, device='cuda'), torch.arange(W, device='cuda'), indexing='ij')[::-1], -1).float()[None]; u, v = (g[..., 0] - cx[:, None, None]) * fl[:, None, None], g[..., 1] - cy[:, None, None]
    sx, sy = c[:, None, None] * u + i[:, None, None] * v + cx[:, None, None], -i[:, None, None] * u + c[:, None, None] * v + cy[:, None, None]; x = F.grid_sample(x, torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1), padding_mode='border', align_corners=True)
    w, h = r[:, 3] - r[:, 1], r[:, 4] - r[:, 2]; q = torch.stack([torch.stack([e * w / 2, f * h / 2], 1) for e in (-1, 1) for f in (-1, 1)], 1); C, I = torch.cos(a) * z, torch.sin(a) * z; px, py = (C[:, None] * q[..., 0] - I[:, None] * q[..., 1]) * fl[:, None] + cx[:, None], I[:, None] * q[..., 0] + C[:, None] * q[..., 1] + cy[:, None]
    rois = torch.stack([torch.arange(32, device='cuda').float(), px.amin(1).clamp(0), py.amin(1).clamp(0), px.amax(1).clamp(max=W), py.amax(1).clamp(max=H)], 1); x = (x * (.7 + .6 * torch.rand(32, 3, 1, 1, device='cuda')) + .2 * (torch.rand(32, 1, 1, 1, device='cuda') - .5)).clamp(0, 1)
    with torch.autocast('cuda', torch.bfloat16): f = net(x, rois)
    loss = F.cross_entropy(net.last(f.float()), Ya[k], label_smoothing=.1); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sched.step()
    with torch.no_grad(): [o.lerp_(p, .005 if s > 200 else .1) if o.is_floating_point() else o.copy_(p) for o, p in zip(avg.state_dict().values(), net.state_dict().values())]
@torch.no_grad()
def feats(X, R):
    o = []
    for k in torch.arange(len(R), device='cuda').split(32): r = R[k].clone(); x = X[r[:, 0].long()].float() / 255; r[:, 0] = torch.arange(len(k), device='cuda'); o.append(avg(x, r))
    return torch.cat(o)
fa, fb = feats(A, Ra), feats(B, Rb); m = ConeMemory(); m.write(fa.double().cpu(), Ya.cpu().numpy()); cl = np.array(sorted(m.means)); p = m.probabilities(fb.double().cpu(), list(cl))['fused']; y = Yb.cpu().numpy()
print(f'RESULT {mode} start {start.split("/")[-3] if "/" in start else start} seed {seed}: cones {100 * (cl[p.argmax(1)] == y).mean():.1f}, own classifier {100 * float((avg.last(fb).argmax(1) == Yb).float().mean()):.1f}, loss {float(loss):.2f}, {time.time() - clock:.0f} s', flush=True)
