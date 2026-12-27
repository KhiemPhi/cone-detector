"""GC6D: can a small layer learn which cells of a box belong to its object? The detector stays as it is; only the layer is trained.
    CUDA_VISIBLE_DEVICES=1 python scripts/reader_check.py <run dir> [test images] [train images]
Cells: 7 x 7 RoIAlign of the layers. The layer sees each cell, the box's mean, and the place in the box, and gives a weight per cell.
taught by 'names' (needs only the labels we have) or 'masks' (upper limit); on the boxes of all tasks or of task 1 only."""
import runpy, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path[:0] = ['.', 'scripts']
sys.argv = [sys.argv[0], sys.argv[1], *(sys.argv[2:4] or ['350', '1500'])]
src = open('scripts/pool_check.py').read().split("@torch.no_grad()\ndef read")[0]
exec(compile(src, 'pool_check', 'exec'))

@torch.no_grad()
def cells(items):
    R, Y, M, O = [], [], [], []
    for x, b, y, w, s, ok in torch.utils.data.DataLoader(Frames(items), 1, num_workers=5, collate_fn=lambda v: v[0]):
        net(x[None].cuda())
        R.append(torch.cat([torchvision.ops.roi_align(store[i].float(), [b.float().cuda()], G, store[i].shape[3] / 640, 2, True) for i in LAYERS], 1).half().cpu())
        Y.append(y); M.append(w[:, 0]); O.append(ok)
    return torch.cat(R), np.concatenate(Y), torch.cat(M), np.concatenate(O)

class Reader(nn.Module):
    def __init__(self, D, mu, sd, k=64):
        super().__init__()
        self.register_buffer('mu', mu); self.register_buffer('sd', sd)
        self.a, self.b, self.p = nn.Conv2d(D, k, 1), nn.Linear(D, k), nn.Parameter(torch.zeros(1, k, G, G)); self.o = nn.Sequential(nn.BatchNorm2d(k), nn.SiLU(), nn.Conv2d(k, k, 3, padding=1), nn.SiLU(), nn.Conv2d(k, 1, 1))
        nn.init.zeros_(self.o[-1].weight); nn.init.constant_(self.o[-1].bias, 2.)
    def forward(self, r):
        z = (r - self.mu) / self.sd
        return self.o(self.a(z) + self.b(z.mean((2, 3)))[..., None, None] + self.p)
def pool(r, l):
    v = l.sigmoid()
    return torch.cat([(r * v).sum((2, 3)) / v.sum((2, 3)).clamp(min=1e-3), (r * v).amax((2, 3))], 1)

te = cells(pick([x for x in d.test if x[1]], nt)); per = [cells(pick([x for x in d.task_images(t)[0] if x[1]], nr // T * (1 if t else 1))) for t in range(T)]
tr = [torch.cat([p[0] for p in per]), np.concatenate([p[1] for p in per]), torch.cat([p[2] for p in per]), np.concatenate([p[3] for p in per])]
first = np.arange(len(tr[1])) < len(per[0][1])
print(len(tr[1]), 'training boxes,', len(te[1]), 'test boxes', flush=True)
mu, sd = tr[0].float().mean((0, 2, 3))[None, :, None, None].cuda(), tr[0].float().std((0, 2, 3))[None, :, None, None].clamp(min=1e-3).cuda()

def grade(label, model):
    def feats(R):
        with torch.no_grad(): return torch.cat([pool(r, model(r) if model else torch.full((len(r), 1, G, G), 20., device='cuda')).cpu() for r in (v.float().cuda() for v in R.split(1024))])
    m = ConeMemory(); m.write(feats(tr[0]), tr[1]); cl = np.array(sorted(m.means)); ok = cl[m.probabilities(feats(te[0]), list(cl))['fused'].argmax(1)] == te[1]
    line = f'{label:32s} right {100*ok.mean():.1f} %   on boxes with a mask {100*ok[te[3]].mean():.1f} %'
    if model:
        with torch.no_grad(): l = torch.cat([model(r.float().cuda()).cpu() for r in te[0].split(1024)])[:, 0]
        a, b = (l > 0)[te[3]], (te[2] > .5)[te[3]]; line += f'   cells right {100*(a == b).float().mean():.0f} %'
    print(line, flush=True)

grade('whole box, as now', None)
for how in ('names', 'masks'):
    for where, use in (('all tasks', np.ones(len(first), bool)), ('task 1 only', first)):
        torch.manual_seed(0); model = Reader(tr[0].shape[1], mu, sd).cuda(); idx = np.nonzero(use & (tr[3] | (how == 'names')))[0]
        D2 = 2 * tr[0].shape[1]; cls = nn.Sequential(nn.BatchNorm1d(D2, affine=False), nn.Dropout(.3), nn.Linear(D2, 200)).cuda()
        opt = torch.optim.AdamW([*model.parameters(), *cls.parameters()], 1e-3, weight_decay=.05); steps = 1500; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps)
        for _ in range(steps):
            i = np.random.choice(idx, 256); r = tr[0][i].float().cuda()
            turn = np.random.rand() < .5
            if turn: r = r.flip(3)
            l = model(r)
            if how == 'names': loss = F.cross_entropy(cls(pool(r, l)), torch.tensor(tr[1][i]).cuda(), label_smoothing=.1)
            else:
                goal = tr[2][i].cuda()[:, None]; goal = goal.flip(3) if turn else goal
                loss = F.binary_cross_entropy_with_logits(l, goal)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        grade(f'taught by {how}, {where}', model.eval())
