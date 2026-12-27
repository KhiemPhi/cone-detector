"""A cell head beside a detector that keeps learning, replayed over the ten tasks (scripts/cell_cache.py). Whole scenes are held out of everything.
python scripts/cell_stream.py <cache dir> <name> [key=value]
kind; hold: weight of "the head says of the new detector's cells what the old head said of the old detector's"; old: weight of old classes drawn from their stored cones;
keep: weight of agreeing with the old classifier on the old classes; steps, first (steps of task 1), save"""
import sys, os, copy, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0] = ['.', 'scripts']
from cell_probe import CellHead
from yolo.cone_native import ConeMemory, linear
mean_max = lambda c: torch.cat([c.mean((2, 3)), c.amax((2, 3))], 1)

@torch.no_grad()
def features(net, cells):
    """head's numbers beside the box average"""
    net.eval(); return torch.cat([torch.cat([net(c), mean_max(c)], 1).cpu() for c in (b.cuda().float() for b in cells.split(2048))]).double()

def part(m, s):
    o = ConeMemory(); o.means = {c: v[s] for c, v in m.means.items()}; o.rays = {c: v[:, s] for c, v in m.rays.items()}; o.counts, o.weights, o.scatter = m.counts, m.weights, m.scatter[s][:, s]; return o

def pick(X, v, k):
    """cells of a batch; X may stay in main memory when a task has too many boxes for the GPU"""
    return X[v, k].float() if X.is_cuda else X[v.cpu() if torch.is_tensor(v) else v, k.cpu()].cuda(non_blocking=True).float()

def soft(logits, t, seen, ls):
    """cross-entropy with label smoothing over the classes seen so far"""
    q = logits.masked_fill(~seen, -1e4).log_softmax(1); return -(1 - ls) * q.gather(1, t[:, None])[:, 0] - ls * q[:, seen].mean(1)

def covered(x, xo, share):
    """a neighbour covers part of the box: a rectangle of cells comes from another box, the same one for both detectors"""
    n = len(x); o = torch.randperm(n, device='cuda'); lo = torch.randint(0, 7, (n, 2), device='cuda'); hi = lo + torch.randint(1, 6, (n, 2), device='cuda'); g = torch.arange(7, device='cuda')
    m = (((g >= lo[:, :1]) & (g < hi[:, :1]))[:, :, None] & ((g >= lo[:, 1:]) & (g < hi[:, 1:]))[:, None, :] & (torch.rand(n, device='cuda') < share)[:, None, None])[:, None]
    return torch.where(m, x[o], x), None if xo is None else torch.where(m, xo[o], xo)

@torch.no_grad()
def cluster(x, k, w=None, rounds=15):
    """k-means on the GPU -> which cluster each row is in"""
    k = min(k, len(x)); w = torch.ones(len(x), device=x.device) if w is None else w; x = (x - x.mean(0)) / x.std(0, correction=0).clamp(min=1e-4); c = x[torch.randperm(len(x), device=x.device)[:k]]
    for _ in range(rounds):
        at = torch.cdist(x, c).argmin(1); n = torch.zeros(k, device=x.device).index_add_(0, at, w); c = torch.where(n[:, None] > 0, torch.zeros_like(c).index_add_(0, at, x * w[:, None]) / n.clamp(min=1e-6)[:, None], c)
    return at

class Grids:
    """cones over the whole 7 x 7 grid of a box: per class K average grids (never single boxes) with their counts; they follow the detector by one linear map per cell"""
    def __init__(self, k): self.k, self.g, self.n = k, {}, {}
    @torch.no_grad()
    def average(self, X, y):
        """-> centres (m, 512, 7, 7), their class, their count, and the centre each box belongs to"""
        own, G, C, N = torch.zeros(len(y), dtype=torch.long, device='cuda'), [], [], []
        for c in y.unique().tolist():
            i = (y == c).nonzero()[:, 0]; x = pick(X, 0, i); at = cluster(mean_max(x), self.k)
            for j in at.unique().tolist(): q = at == j; own[i[q]] = len(G); G.append(x[q].mean(0)); C.append(c); N.append(int(q.sum()))
        return torch.stack(G), torch.tensor(C, device='cuda'), torch.tensor(N, device='cuda').float(), own
    @torch.no_grad()
    def write(self, G, C, N):
        for c in C.unique().tolist():
            g, n = G[C == c], N[C == c]
            if c in self.g:
                g, n = torch.cat([self.g[c], g]), torch.cat([self.n[c], n]); at = cluster(mean_max(g), self.k, n); u = at.unique(); g = torch.stack([(g[at == j] * n[at == j][:, None, None, None]).sum(0) / n[at == j].sum() for j in u]); n = torch.stack([n[at == j].sum() for j in u])
            self.g[c], self.n[c] = g, n
    @torch.no_grad()
    def compress(self, r):
        """keeps r numbers per pattern on r directions shared by all classes (what is stored); returns the share of the variation that is kept"""
        c = list(self.g); x = torch.cat([self.g[k].flatten(1) for k in c]).float(); mid = x.mean(0); z = x - mid
        if len(z) <= r: return 1.
        e, v = torch.linalg.eigh(z @ z.T); v = v[:, -r:]; w = v @ (v.T @ z) + mid; kept = float(e[-r:].sum() / e.sum()); self.g = {k: q.view(-1, 512, 7, 7) for k, q in zip(c, w.split([len(self.g[k]) for k in c]))}; return kept
    @torch.no_grad()
    def move(self, Xo, X):
        k = torch.randperm(X.shape[1])[:3000].cuda(); f = lambda x: x.permute(0, 2, 3, 1).flatten(0, 2).double().cpu(); A, b = linear(f(pick(Xo, 0, k)), f(pick(X, 0, k))); A, b = A.float().cuda(), b.float().cuda()
        return {c: torch.einsum('ncij,cd->ndij', g, A) + b[None, :, None, None] for c, g in self.g.items()}

class Future(nn.Module):
    """the head's numbers of an object in one picture + where its box is + how the camera then moves -> the head's numbers of it in the other picture"""
    def __init__(self, D, out): super().__init__(); self.same = D == out; self.net = nn.Sequential(nn.Linear(D + 16, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, out))
    def forward(self, f, where, action): return self.net(torch.cat([f, where, action], 1)) + (f if self.same else 0.)

class Pairs:
    """boxes of the same object in two pictures of a scene (scripts/view_index.py). The dataset's cam_*_w2c is camera -> room."""
    def __init__(self, r):
        self.R, self.t, c = r[:, 7:16].reshape(-1, 3, 3), r[:, 16:19], r[:, 4:7]; self.box = r[:, 19:23]; room = np.einsum('nij,nj->ni', self.R, c) + self.t; group = {}
        for i, k in enumerate(zip(r[:, 0], r[:, 24])): group.setdefault(k, []).append(i)
        a, b = [], []
        for g in group.values():
            g = np.array(g); near = np.linalg.norm(room[g][:, None] - room[g][None], axis=2) < 20; near &= r[g, 1][:, None] != r[g, 1][None]; i, j = near.nonzero(); a.append(g[i]); b.append(g[j])
        self.a, self.b = np.concatenate(a), np.concatenate(b); R = np.einsum('nji,njk->nik', self.R[self.b], self.R[self.a]); t = np.einsum('nji,nj->ni', self.R[self.b], self.t[self.a] - self.t[self.b])   # camera a -> camera b
        self.action = torch.from_numpy(np.c_[(R - np.eye(3)).reshape(-1, 9) * 5, t / 200]).float().cuda(); self.where = torch.from_numpy(self.box[self.a] * 2 - 1).float().cuda(); self.a, self.b = torch.from_numpy(self.a).cuda(), torch.from_numpy(self.b).cuda()
        self.turn = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))

def train(X, Xo, y, net, old_net, last, m, a, first, pairs=None, future=None, grids=None):
    """X, Xo (views, boxes, 512, 7, 7): the same boxes seen by the new and by the previous detector"""
    D = net.out[-1].out_features; Y = torch.from_numpy(y).cuda(); V, n = X.shape[:2]; S = a['first'] if first else a['steps']; seen = torch.zeros(200, dtype=torch.bool, device='cuda'); seen[Y] = True; old_last = copy.deepcopy(last); was_seen = torch.zeros_like(seen)
    if old_net:
        old_net.eval(); old = sorted(m.means); oc = torch.tensor(old, device='cuda'); was_seen[oc] = True; seen[oc] = True; h = part(m, slice(0, D)); rays = torch.stack([F.pad(torch.from_numpy(h.rays[c]), (0, 0, 0, 8 - len(h.rays[c]))) for c in old]).float().cuda()
        rw = torch.tensor(np.stack([np.pad(h.weights[c], (0, 8 - len(h.weights[c]))) for c in old])).float().cuda(); C = h.scatter / sum(m.counts.values()); root = torch.linalg.cholesky(C + 1e-5 * C.diagonal().mean() * torch.eye(D, dtype=C.dtype)).T.float().cuda()
        gone = torch.tensor(~np.isin(old, y)).float().cuda() * .9 + .1                                  # classes without boxes in this task matter most
    fake = None
    if grids is not None:                                         # today's boxes around their averages: how real boxes vary; old classes borrow that variation
        G, GC, GN, own = grids.average(X, Y)
        if old_net and grids.g:
            moved = grids.move(Xo, X); Go = torch.stack([pick(Xo, 0, (own == j).nonzero()[:, 0]).mean(0) for j in range(len(G))]); O, On = torch.cat([grids.g[c] for c in old]), torch.cat([moved[c] for c in old]); Oc = torch.cat([torch.full((len(grids.g[c]),), c) for c in old]).cuda()
            Ow = torch.cat([grids.n[c] / grids.n[c].sum() for c in old]); Ow = Ow * gone[torch.searchsorted(oc, Oc)]; counts = [grids.n[c] for c in old]; grids.g = moved; fake = True
    mass = torch.ones(200, device='cuda') / 200
    opt = torch.optim.AdamW([*net.parameters(), *last.parameters(), *(future.parameters() if future else [])], a['lr'], weight_decay=a['wd']); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a['lr'], S); p = 1 / torch.bincount(Y, minlength=200).float()[Y].sqrt(); log = []; net.train(); told, slow = [], copy.deepcopy(net).eval() if future else None
    for s in range(S):
        k = torch.multinomial(p, 512, replacement=True); v = torch.randint(V, (512,), device='cuda'); t = Y[k]; loss = 0.
        x, xo = pick(X, v, k), pick(Xo, v, k) if old_net else None
        if a['erase']: x, xo = covered(x, xo, a['erase'])
        with torch.autocast('cuda', torch.bfloat16):
            f = net(x).float()
            if old_net:
                with torch.no_grad(): g = old_net(xo).float()
        if old_net:
            e = ((f - g).pow(2).mean(0) / g.var(0).clamp(min=1e-4)).mean(); loss = loss + a['hold'] * e; log.append(float(e.detach()))
            if a['keep']: q = 2.; loss = loss + a['keep'] * q * q * F.kl_div((last(f)[:, oc] / q).log_softmax(1), (old_last(g)[:, oc] / q).detach().log_softmax(1), log_target=True, reduction='batchmean')
        ce = F.cross_entropy(last(f).masked_fill(~seen, -1e4), t, reduction='none', ) if not a['ls'] else soft(last(f), t, seen, a['ls']); ce = ce.sum(); num = 512.
        if old_net and a['old']:
            i = torch.multinomial(gone, 512, replacement=True); z = rays[i, torch.multinomial(rw[i], 1)[:, 0]] + torch.randn(512, D, device='cuda') @ root
            ce = ce + a['old'] * (soft(last(z), oc[i], seen, a['ls']).sum() if a['ls'] else F.cross_entropy(last(z).masked_fill(~seen, -1e4), oc[i], reduction='sum')); num += a['old'] * 512
        if fake:                                                  # imagined old boxes through the whole head
            i = torch.multinomial(Ow * (mass[Oc] / mass[oc].mean()).clamp(.1, 10) ** a['hard'], a['gn'], replacement=True); r = torch.multinomial(p, a['gn'], replacement=True); fl = torch.rand(a['gn'], device='cuda') < .5; turn = lambda z: torch.where(fl[:, None, None, None], z.flip(3), z)
            zn, zo = turn(On[i] + a['vary'] * (pick(X, 0, r) - G[own[r]])), turn(O[i] + a['vary'] * (pick(Xo, 0, r) - Go[own[r]]))
            if a['gerase']: zn, zo = covered(zn, zo, a['gerase'])
            with torch.autocast('cuda', torch.bfloat16):
                fn = net(zn).float()
                with torch.no_grad(): fo = old_net(zo).float()
            loss = loss + a['ghold'] * ((fn - fo).pow(2).mean(0) / g.var(0).clamp(min=1e-4)).mean(); ce = ce + a['gw'] * (soft(last(fn), Oc[i], seen, a['ls']).sum()); num += a['gw'] * a['gn']
            if a['hard']:
                with torch.no_grad(): mass.lerp_(last(f).masked_fill(~seen, -1e4).softmax(1).scatter(1, t[:, None], 0.).mean(0), .05)
        loss = loss + ce / num
        if future:                                                # what will this object look like from there? Told by a slow copy of the head
            q = torch.randint(len(pairs.a), (256,), device='cuda')
            with torch.autocast('cuda', torch.bfloat16):
                here = net(pick(X, 0, pairs.a[q])).float()
                with torch.no_grad(): there = slow(pick(X, 0, pairs.b[q])).float() if a['of'] == 'head' else mean_max(pick(X, 0, pairs.b[q])).float()
            mid, dev = there.mean(0), there.std(0).clamp(min=1e-3); act = pairs.action[q] * (a['future'] == 'move'); guess = future((here - (mid if a['of'] == 'head' else here.detach().mean(0))) / (dev if a['of'] == 'head' else here.detach().std(0).clamp(min=1e-3)), pairs.where[q], act); e = 1 - F.cosine_similarity(guess, (there - mid) / dev, dim=1).mean(); loss = loss + a['fw'] * e; told.append(float(e.detach()))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sched.step()
        if future:
            with torch.no_grad(): [u.lerp_(w, .01) if u.is_floating_point() else u.copy_(w) for u, w in zip(slow.state_dict().values(), net.state_dict().values())]
    if grids is not None:
        grids.write(G, GC, GN)
        if a['rank']: print(f'    {sum(len(g) for g in grids.g.values())} patterns, {100 * grids.compress(a["rank"]):.0f} % of their variation kept', flush=True)
        if fake and a['mapfake']:                                 # pairs for the cone map: imagined old boxes as both detectors would see them
            net.eval(); rows = []
            with torch.no_grad():
                for _ in range(a['mapfake'] // 512):
                    i = torch.multinomial(torch.cat([grids_n / grids_n.sum() for grids_n in counts]), 512, replacement=True); r = torch.randint(n, (512,), device='cuda'); zn, zo = On[i] + a['vary'] * (pick(X, 0, r) - G[own[r]]), O[i] + a['vary'] * (pick(Xo, 0, r) - Go[own[r]])
                    rows.append((torch.cat([old_net(zo), mean_max(zo)], 1).cpu(), torch.cat([net(zn), mean_max(zn)], 1).cpu()))
            grids.pairs = tuple(torch.cat(v).double() for v in zip(*rows))
    if told: print(f'    prediction error {np.mean(told[:50]):.3f} -> {np.mean(told[-50:]):.3f}, {len(pairs.a)} pairs, turn {np.median(pairs.turn):.0f} deg', flush=True)
    return float(ce.detach() / num), float(np.mean(log[-50:])) if log else 0.

def grade(m, D, f, y, last, home, visible=None):
    cl = np.array(sorted(m.means)); lp = {k: np.log(part(m, s).probabilities(f[:, s], list(cl))['fused'] + 1e-12) for k, s in dict(box=slice(D, None), head=slice(0, D)).items()}; lp['added'] = lp['box'] + lp['head']
    lp['both'] = m.probabilities(f, list(cl))['fused']
    with torch.no_grad(): lp['linear'] = last(f[:, :D].float().cuda())[:, torch.from_numpy(cl).cuda()].cpu().numpy()
    ok = {k: cl[v.argmax(1)] == y for k, v in lp.items()}; of = np.array([home[c] for c in y])
    if visible is not None: print('    by visible share (<.5, .5-.9, >.9; %d %d %d boxes):' % tuple(((visible >= u) & (visible < w)).sum() for u, w in ((0, .5), (.5, .9), (.9, 2))), {k: [round(100 * v[(visible >= u) & (visible < w)].mean(), 1) for u, w in ((0, .5), (.5, .9), (.9, 2))] for k, v in ok.items() if k in ('box', 'head', 'added')}, flush=True)
    return {k: (100 * v.mean(), [round(100 * v[of == i].mean()) for i in sorted(set(of))]) for k, v in ok.items()}

if __name__ == '__main__':
    from cell_cache import data
    where, name = sys.argv[1:3]; a = dict(kind='attn', dim=128, hold=5., old=1., keep=0., steps=1000, first=2000, lr=2e-3, tasks=10, seed=0, save='', every=0, big='', nv=99, grid=0, mapfake=0, rank=0, gn=256, gw=1., ghold=2., vary=1., gerase=0., hard=0., future='none', of='head', fw=1., ls=0., erase=0., drop=.2, wd=.05); a.update({k: type(a[k])(v) for k, v in (z.split('=') for z in sys.argv[3:])}); torch.manual_seed(a['seed']); np.random.seed(a['seed'])
    d = data(); home = {c: i for i, t in enumerate(d.tasks) for c in t}
    tests = {10: [f'all_{g}' for g in ('1_2_3', '4_5_6', '7_8', '9_10')], 4: ['at4']}; load = lambda f: torch.load(f'{where}/{f}.pt', map_location='cpu', mmap=True)
    u = np.zeros(5, int) if a['every'] or os.environ.get('HELD') else np.unique(torch.cat([load(f)['scene'] for f in tests[10]]).numpy()); held = np.random.default_rng(0).permutation(u)[:len(u) // 5]; D = a['dim']
    if os.environ.get('HELD'): held, tests = np.array([1]), {d.nb_tasks: ['all']}   # the late frames of every clip
    if a['every']: held, tests = held[:0], {}                         # all scenes, for the real test set
    m, net, last, clock, saved = ConeMemory(), CellHead(a['kind'], D, drop=a['drop']).cuda(), nn.Linear(D, 200).cuda(), time.time(), {}
    future, views = Future(D, D if a['of'] == 'head' else 1024).cuda() if a['future'] != 'none' else None, torch.load(f'{where}/views.pt') if os.path.exists(f'{where}/views.pt') else None
    grids = Grids(a['grid']) if a['grid'] else None
    for t in range(1, min(a['tasks'], d.nb_tasks) + 1):
        if a['big']:                                              # tasks are cached one after the other by another process and deleted when every reader is done
            f = f"{a['big']}/t{t}.pt"
            while not os.path.exists(f + '.ready'): time.sleep(2)
            c = torch.load(f, map_location='cpu', mmap=True)
        else: c = load(f't{t}')
        ok = torch.from_numpy(~np.isin(c['scene'].numpy(), held)); y = c['y'][ok].numpy(); X, *Xo = [q.view(c['views'], -1, 512, 7, 7)[:a['nv']][:, ok] for q in c['cells']]; X, Xo = (X, Xo) if a['big'] else (X.cuda(), [q.cuda() for q in Xo]); Xo = Xo[0] if Xo else None; old_net = copy.deepcopy(net) if t > 1 else None
        ce, e = train(X, Xo, y, net, old_net, last, m, a, t == 1, Pairs(views[f't{t}'][ok].numpy()) if future else None, future, grids); f = features(net, X[0]); err = 0.
        if t > 1: g = features(old_net, Xo[0]); ex = getattr(grids, 'pairs', None); A, b = linear(g, f) if ex is None else linear(torch.cat([g, ex[0]]), torch.cat([f, ex[1]]), torch.cat([torch.full((len(g),), .5 / len(g)), torch.full((len(ex[0]),), .5 / len(ex[0]))]).double()); err = ((g @ A + b - f).pow(2).mean(0) / f.var(0).clamp(min=1e-8))[:D].mean(); m.move(A, b)
        m.write(f, y); del X, Xo; torch.cuda.empty_cache(); a['big'] and open(f"{a['big']}/t{t}.pt.done_{name}", 'w').close(); print(f'{name} task {t}: loss {ce:.2f}, held {e:.3f}, map error {err:.3f}, {time.time() - clock:.0f} s', flush=True)
        if a['save']: saved[t] = dict(net=copy.deepcopy(net).cpu().state_dict(), last=copy.deepcopy(last).cpu().state_dict(), memory=copy.deepcopy(m.__dict__), settings=a)
        if t in tests:
            P = [load(q) for q in tests[t]]; w = [torch.from_numpy(np.isin(p['scene'].numpy(), held) & np.isin(p['y'].numpy(), sorted(m.means))) for p in P]; ty = torch.cat([p['y'][k] for p, k in zip(P, w)]).numpy(); F_ = torch.cat([features(net, p['cells'][0][:len(p['y'])][k]) for p, k in zip(P, w)])
            for k, (v, by) in grade(m, D, F_, ty, last, home, torch.cat([views[q][k][:, 3] for q, k in zip(tests[t], w)]).numpy() if views else None).items(): print(f'{name} AFTER {t} {k:6s} {v:.1f}  {by}', flush=True)
    if a['save']: torch.save(saved, a['save'])
