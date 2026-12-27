"""Upper limits for heads on the backbone cells of a box; all tasks at once on the last detector, whole scenes held out.
python scripts/cell_probe.py <files, comma separated> <reader> [steps] [key=value]   reader: mlp | attn | conv | trans"""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0] = ['.', 'scripts']
from yolo.cone_native import ConeMemory

class CellHead(nn.Module):
    """box cells (n, 512, 7, 7) -> dim numbers. mlp: mean and max only; attn: a learned weight per cell; conv: two depthwise blocks, then attn; trans: two attention blocks over the cells"""
    def __init__(self, kind, dim=128, width=512, inner=192, drop=.2):
        super().__init__(); self.kind = kind; size = 1024
        if kind != 'mlp':
            self.norm = nn.BatchNorm2d(512); self.inside = nn.Conv2d(512, inner, 1); self.place = nn.Parameter(torch.zeros(1, inner, 7, 7)); size += 2 * inner
            block = lambda: nn.Sequential(nn.Conv2d(inner, inner, 3, 1, 1, groups=inner, bias=False), nn.BatchNorm2d(inner), nn.SiLU(), nn.Conv2d(inner, inner, 1, bias=False), nn.BatchNorm2d(inner), nn.SiLU())
            self.body = nn.Sequential(block(), block()) if kind == 'conv' else nn.TransformerEncoder(nn.TransformerEncoderLayer(inner, 4, 2 * inner, .1, 'gelu', batch_first=True, norm_first=True), 2) if kind == 'trans' else nn.SiLU()
            self.look = nn.Conv2d(inner, 2, 1)
        self.out = nn.Sequential(nn.BatchNorm1d(size), nn.Dropout(drop), nn.Linear(size, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop), nn.Linear(width, dim))
    def forward(self, c):
        parts = [c.mean((2, 3)), c.amax((2, 3))]
        if self.kind != 'mlp':
            v = self.inside(self.norm(c)) + self.place; v = self.body(v.flatten(2).transpose(1, 2)).transpose(1, 2).view_as(v) if self.kind == 'trans' else self.body(v)
            w = self.look(v).flatten(2).softmax(2); parts.append(torch.einsum('ncx,nhx->nhc', v.flatten(2), w).flatten(1))
        return self.out(torch.cat(parts, 1))

if __name__ == '__main__':
    files, kind = sys.argv[1].split(','), sys.argv[2]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2500; a = dict(dim=128, width=512, wd=.05, drop=.2, erase=0., mix=0., seed=0); a.update({k: type(a[k])(v) for k, v in (z.split('=') for z in sys.argv[4:])}); torch.manual_seed(a['seed'])
    P = [torch.load(f, map_location='cpu') for f in files]; V = P[0]['views']; y, scene, task = (torch.cat([p[k] for p in P]).numpy() for k in ('y', 'scene', 'task')); n = len(y)
    X = torch.cat([p['cells'][0].view(V, -1, 512, 7, 7) for p in P], 1).cuda(); del P
    u = np.unique(scene); held = np.isin(scene, np.random.default_rng(0).permutation(u)[:len(u) // 5]); test = held & np.isin(y, y[~held]); Y = torch.from_numpy(y).cuda(); rows = torch.from_numpy((~held).nonzero()[0]).cuda()
    def grade(name, f, other=None):
        m = ConeMemory(); m.write(f[torch.from_numpy(~held)], y[~held]); cl = np.array(sorted(m.means)); p = np.log(m.probabilities(f[torch.from_numpy(test)], list(cl))['fused'] + 1e-12); s = lambda p: 100 * (cl[p.argmax(1)] == y[test]).mean()
        print(f'{kind} {sys.argv[4:]} {name}: {s(p):.1f}' + (f', added to box average {s(p + other):.1f}' if other is not None else ''), flush=True); return p
    with torch.no_grad(): base = grade('box average', torch.cat([torch.cat([c.float().mean((2, 3)), c.float().amax((2, 3))], 1).cpu() for c in X[0].split(4096)]).double())
    net, last, clock = CellHead(kind, a['dim'], a['width'], drop=a['drop']).cuda(), nn.Linear(a['dim'], 200).cuda(), time.time(); opt = torch.optim.AdamW([*net.parameters(), *last.parameters()], 2e-3, weight_decay=a['wd']); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    p = 1 / torch.bincount(Y[rows], minlength=200).float()[Y[rows]].sqrt()
    for s in range(steps):
        k = rows[torch.multinomial(p, 512, replacement=True)]; x = X[torch.randint(V, (512,), device='cuda'), k].float(); t = Y[k]
        if a['erase']:                                            # a neighbour covers part of the box: a rectangle of cells comes from another box
            o = torch.randperm(512, device='cuda'); lo = torch.randint(0, 7, (512, 2), device='cuda'); hi = lo + torch.randint(1, 6, (512, 2), device='cuda'); g = torch.arange(7, device='cuda')
            m = ((g >= lo[:, :1]) & (g < hi[:, :1]))[:, :, None] & ((g >= lo[:, 1:]) & (g < hi[:, 1:]))[:, None, :]; m &= (torch.rand(512, device='cuda') < a['erase'])[:, None, None]; x = torch.where(m[:, None], x[o], x)
        loss = F.cross_entropy(last(net(x)), t, label_smoothing=.1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): f = torch.cat([net(c.float()).cpu() for c in X[0].split(2048)]).double()
    print(f'{kind}: {sum(q.numel() for q in net.parameters()) / 1e6:.2f} M weights, loss {float(loss):.2f}, {time.time() - clock:.0f} s'); grade('head', f, base)
