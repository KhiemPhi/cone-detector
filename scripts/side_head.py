"""A cone head trained beside a detector that keeps learning, replayed over the stream from scripts/side_cache.py; the detector never feels it.
python scripts/side_head.py <cache dir> <name> key=value ...     prints naming accuracy on validation boxes (true boxes): box average, head, scores added
keys: hold (weight of "the head says of the new detector what it said of the old one"), old (weight of stored cones in the cone loss), dim, steps,
      grow (new numbers per task, the earlier ones only held), joint=1 (upper limit: all tasks at once on the last detector), save=<file>, tasks"""
import sys, copy, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from yolo.cone_head import ConeHead
from yolo.cone_native import ConeMemory, linear
CH, K, BATCH = (64, 128, 256), 8, 768

def depthwise(block, x):
    """a 3 x 3 depthwise block without padding; written out, because the library re-plans its convolution (300 ms) for every new batch size"""
    return block.act(block.bn(torch.einsum('ncabij,cij->ncab', x.unfold(2, 3, 1).unfold(3, 3, 1), block.conv.weight[:, 0])))

def run_patches(head, levels, n):
    """[(patches (m, c, 5, 5), rows (m,))] -> (n, dim): exactly what the head gives at the middle of each patch"""
    out = None
    for level, (p, own) in zip(head.levels, levels):
        if len(own) < 2: continue
        v = level[4](level[3](depthwise(level[2], level[1](depthwise(level[0], p.float()))))).flatten(1)
        out = torch.zeros(n, v.shape[1], device=v.device) if out is None else out; out = out.index_copy(0, own, v.float())
    return out

class Data:
    """cached boxes on the GPU"""
    def __init__(self, o, y):
        self.n, self.y, self.weight, self.box = len(y), y.cuda(), o['weight'].cuda().float(), o['box'].float()
        self.levels, self.where = [], torch.zeros(self.n, 3, 2, dtype=torch.long, device='cuda')      # (box, point) -> level, row
        for l, (p, own) in enumerate(o['levels']):
            own = own.long().cuda(); self.levels.append(p.cuda()); self.where[own[:, 0], own[:, 1], 0] = l; self.where[own[:, 0], own[:, 1], 1] = torch.arange(len(own), device='cuda')
    def take(self, k):
        w = self.where[k].flatten(0, 1); out = []
        for l, p in enumerate(self.levels): own = (w[:, 0] == l).nonzero()[:, 0]; out.append((p[w[own, 1]], own))
        return out, 3 * len(k)
    def read(self, head, k, one=False):
        f = run_patches(head, *self.take(k)).view(len(k), 3, -1); w = self.weight[k]
        w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
        if one:                                                   # half of the boxes at one of their points
            r = F.one_hot(torch.randint(3, (len(k),), device='cuda'), 3).float(); m = (torch.rand(len(k), 1, device='cuda') < .5).float(); w = m * r + (1 - m) * w
        return (f * w[..., None]).sum(1), f
    @torch.no_grad()
    def all(self, heads):
        [h.eval() for h in heads]; return torch.cat([torch.cat([self.read(h, k)[0] for h in heads], 1) for k in torch.arange(self.n, device='cuda').split(2048)]).cpu()

def train(data, old_data, heads, old_heads, memory, a, new_from):
    """heads: all of them; those before new_from are only held"""
    [h.train() for h in heads]; y = data.y; classes = y.unique(); D = sum(h.dim for h in heads)
    old = sorted(memory.means) if memory else []; nc = int(max(max(old, default=0), int(classes.max()))) + 1
    rays = torch.nn.Parameter(F.normalize(torch.randn(nc, K, D, device='cuda'), dim=2)); seen = torch.zeros(nc, dtype=torch.bool, device='cuda'); seen[classes] = True
    H = sum(h.dim for h in old_heads) if old_heads else 0; fixed = None
    if old and H == D and a['old']:
        fixed = torch.stack([torch.from_numpy(memory.rays[c])[:, :H].float() for c in old]).cuda(); fc = torch.tensor(old, device='cuda'); seen[fc] = True
        root = torch.linalg.cholesky(memory.scatter[:H, :H] / sum(memory.counts.values()) + 1e-6 * torch.eye(H, dtype=torch.double)).T.float().cuda()
    opt = torch.optim.AdamW([dict(params=[p for h in heads for p in h.parameters()], lr=2e-3), dict(params=[rays], lr=2e-2)], weight_decay=1e-4)
    S = a['steps']; sched = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-3, 2e-2], S, pct_start=.1); avg = copy.deepcopy(heads); log = []
    center, scale = None, None; p = 1. / torch.bincount(y).float()[y].sqrt()
    for s in range(S):
        k = torch.multinomial(p, BATCH, replacement=True); parts = [data.read(h, k, True) for h in heads]; x = torch.cat([v for v, _ in parts], 1); t = y[k]; loss = 0.
        if old_heads:
            with torch.no_grad(): was = [old_data.read(h, k)[1] for h in old_heads]
            for (_, n), o in zip(parts, was): e = ((n - o).pow(2).mean((0, 1)) / o.flatten(0, 1).var(0).clamp(min=1e-4)).mean(); loss = loss + a['hold'] * e; log.append(float(e.detach()))
        if fixed is not None:
            q = torch.randint(len(old), (BATCH // 2,), device='cuda'); z = fixed[q, torch.randint(K, (len(q),), device='cuda') % fixed.shape[1]] + torch.randn(len(q), H, device='cuda') @ root
            x, t = torch.cat([x, z]), torch.cat([t, fc[q]])
        c, d = x.detach().mean(0), x.detach().std(0); center, scale = (c, d) if center is None else (.99 * center + .01 * c, .99 * scale + .01 * d)
        unit = lambda v: F.normalize((v - center) / scale.clamp(min=.05 * float(scale.median()) + 1e-6), dim=-1)
        R = F.normalize(rays, dim=2)
        if fixed is not None:
            gone = ~torch.isin(fc, classes); R = R.index_copy(0, fc[gone], unit(fixed)[gone]) if gone.any() else R
        cos = torch.einsum('nd,ckd->nck', unit(x), R); v = (torch.softmax(10 * cos, 2) * cos).sum(2) - .1 * F.one_hot(t, nc)
        ce = F.cross_entropy((20 * v).masked_fill(~seen, -1e4), t, reduction='none', label_smoothing=0.); w = torch.ones_like(ce); w[BATCH:] = a['old']
        loss = loss + (ce * w).sum() / w.sum(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for h, g in zip(heads, avg):
                for u, v in zip(h.state_dict().values(), g.state_dict().values()): v.lerp_(u, min(.05, 1.)) if v.is_floating_point() else v.copy_(u)
    return avg, float(ce.detach().mean()), float(np.mean(log[-50:])) if log else 0.

def part(m, s):
    o = ConeMemory(); o.means = {c: v[s] for c, v in m.means.items()}; o.rays = {c: v[:, s] for c, v in m.rays.items()}; o.counts, o.weights, o.scatter = m.counts, m.weights, m.scatter[s][:, s]; return o

def grade(m, H, f, y, task):
    cl = sorted(m.means); ok = {}; lp = {k: np.log(part(m, s).probabilities(f[:, s], cl)['fused'] + 1e-12) for k, s in dict(box=slice(H, None), head=slice(0, H)).items()}
    lp['added'] = lp['box'] + lp['head']
    for k, v in lp.items(): ok[k] = np.array(cl)[v.argmax(1)] == y
    of = np.array([task[c] for c in y]); return {k: (100 * v.mean(), [round(100 * v[of == i].mean()) for i in sorted(set(of))]) for k, v in ok.items()}

if __name__ == '__main__':
    from yolo.data import DataManager
    where, name = sys.argv[1:3]; a = dict(hold=5., old=1., dim=128, steps=1200, grow=0, joint=0, tasks=10, save=''); a.update({k: type(a[k])(v) for k, v in (z.split('=') for z in sys.argv[3:])})
    torch.manual_seed(0); np.random.seed(0); d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); task = {c: i for i, t in enumerate(d.tasks) for c in t}
    new_head = lambda n: ConeHead(CH, n).cuda(); m, heads, saved, clock = ConeMemory(), [], {}, time.time()
    for t in ([9] if a['joint'] else range(a['tasks'])):
        c = torch.load(f'{where}/task{t + 1}.pt', map_location='cpu', mmap=True)
        o, y = (c['all'], c['all_y']) if a['joint'] else (c['new'], c['y']); data = Data(o, y); old_data = Data(c['old'], y) if heads else None; old_heads = heads
        if a['grow']: heads = [copy.deepcopy(h) for h in heads] + ([new_head(a['grow'])] if t < 8 else [])
        else: heads = [copy.deepcopy(h) for h in heads] or [new_head(a['dim'])]
        heads, ce, held = train(data, old_data, heads, old_heads, m if old_heads else None, a, 0)
        f = torch.cat([data.all(heads), data.box], 1).double(); error = 0.
        if old_heads:
            g = torch.cat([old_data.all(old_heads), old_data.box], 1).double(); A, b = linear(g, f); r = ((g @ A + b - f).pow(2).mean(0) / f.var(0).clamp(min=1e-8)); H = f.shape[1] - 1024; error = (float(r[:H].mean()), float(r[H:].mean())); m.move(A, b)
        w = slice(None) if a['joint'] else slice(0, len(y) // 3); m.write(f[w], y[w].numpy());   # the plain view
        H = f.shape[1] - 1024; del data, old_data; torch.cuda.empty_cache()
        v = Data(c['val'], c['val_y']); r = grade(m, H, torch.cat([v.all(heads), v.box], 1).double(), c['val_y'].numpy(), task); del v
        print(f'{name} task {t + 1}: loss {ce:.2f} held {held:.3f} map error {error} | ' + ' | '.join(f'{k} {q[0]:.1f} {q[1]}' for k, q in r.items()) + f' | {time.time() - clock:.0f} s', flush=True)
        saved[t + 1] = dict(heads=[h.state_dict() for h in heads], dims=[h.dim for h in heads], memory=copy.deepcopy(m.__dict__))
    if a['save']: torch.save(saved, a['save'])
