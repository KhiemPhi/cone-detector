"""Cone-native detector with a cone head on the box grid and grid cones (method 'grid_cones').

After the detector of a task is trained (yolo/cone_native.py; nothing is frozen), three things follow, on the pictures of this task only:
head        reads the 7 x 7 backbone cells of a box (layers LAYERS) with learned weights per cell -> DIM numbers. It continues from the head of the
            previous task and is held to it: the same box, seen by the old detector + old head and the new detector + new head, gives the same numbers.
grid cones  per class up to PATTERNS average grids (k-means centres, never single boxes), kept as RANK numbers on directions shared by all classes. One
            linear map per cell (old detector -> new) moves them. An old average plus the deviation of one of today's boxes from its own average is an
            imagined old box; the head rehearses on these, partly covered by another box.
cones       means, rays and scatter of the head's numbers and of the box average (ConeMemory), moved by a linear map fitted on today's boxes and on
            imagined old boxes in equal parts. Small tasks have too few boxes for the map without the imagined ones.
Stored between tasks: the detector, the head, the cones. No picture and no single box."""
import copy
import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from yolo.cone_native import LAYERS, Boxes, ConeMemory, ConeNative, linear, name_boxes, predict
from yolo.evaluation import score

DIM, PATTERNS, RANK, SIDE = 128, 24, 512, 7
MANY = 60000            # boxes the head reads at most in a task
FEW = 5000              # boxes in a task: below, short training, and the box average is read beside the head


def mean_max(c):
    return torch.cat([c.mean((2, 3)), c.amax((2, 3))], 1)


class GridHead(nn.Module):
    """cells (n, C, 7, 7) -> (n, DIM)"""

    def __init__(self, channels, dim=DIM, width=512, inner=192, looks=2, drop=.2):
        super().__init__()
        self.norm, self.inside = nn.BatchNorm2d(channels), nn.Conv2d(channels, inner, 1)
        self.place, self.look = nn.Parameter(torch.zeros(1, inner, SIDE, SIDE)), nn.Conv2d(inner, looks, 1)
        size = 2 * channels + looks * inner
        self.out = nn.Sequential(nn.BatchNorm1d(size), nn.Dropout(drop), nn.Linear(size, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop), nn.Linear(width, dim))

    def forward(self, c):
        v = F.silu(self.inside(self.norm(c)) + self.place)
        w = self.look(v).flatten(2).softmax(2)
        return self.out(torch.cat([mean_max(c), torch.einsum('ncx,nhx->nhc', v.flatten(2), w).flatten(1)], 1))


class Cells:
    """a detector that gives the cells of boxes"""

    def __init__(self, net):
        self.net, self.store = net, {}
        self.hooks = [net.model[i].register_forward_hook(lambda _, a, o, i=i: self.store.__setitem__(i, o)) for i in LAYERS]

    @torch.no_grad()
    def __call__(self, x, boxes):
        self.net(x)
        return torch.cat([torchvision.ops.roi_align(self.store[i].float(), boxes, SIDE, self.store[i].shape[3] / x.shape[3], 2, True) for i in LAYERS], 1)

    def close(self):
        [h.remove() for h in self.hooks]


def cells_of(nets, items, size, workers=6):
    """items [(path, (n, 4) relative boxes)] -> per net (2 views: as is, mirrored; boxes; C, 7, 7), half precision, in main memory"""
    readers, out = [Cells(n) for n in nets], [[[], []] for _ in nets]
    for part in torch.utils.data.DataLoader(Boxes(items, size), 16, num_workers=workers, collate_fn=lambda v: v):
        got = [[[None] * len(part) for _ in range(2)] for _ in nets]
        for shape in {tuple(x.shape) for x, _ in part}:
            g = [i for i, (x, _) in enumerate(part) if tuple(x.shape) == shape]
            x, r = torch.stack([part[i][0] for i in g]).cuda(), [part[i][1].float().cuda() for i in g]
            mirrored = [torch.stack([shape[2] - b[:, 2], b[:, 1], shape[2] - b[:, 0], b[:, 3]], 1) for b in r]
            for v, (picture, boxes) in enumerate(((x, r), (x.flip(3), mirrored))):
                for n, reader in enumerate(readers):
                    for i, c in zip(g, reader(picture, boxes).half().cpu().split([len(b) for b in r])):
                        got[n][v][i] = c
        for n in range(len(nets)):
            for v in range(2):
                out[n][v] += got[n][v]
    [r.close() for r in readers]
    return [torch.stack([torch.cat(v) for v in o]) for o in out]


def pick(X, v, k):
    """cells of a batch; X is on the GPU if it fits"""
    return X[v, k].float() if X.is_cuda else X[v.cpu() if torch.is_tensor(v) else v, k.cpu()].cuda(non_blocking=True).float()


def covered(x, xo, share):
    """a neighbour covers part of the box: a rectangle of cells comes from another box, the same one for both detectors"""
    n, g = len(x), torch.arange(SIDE, device='cuda')
    o, lo = torch.randperm(n, device='cuda'), torch.randint(0, SIDE, (n, 2), device='cuda')
    hi = lo + torch.randint(1, 6, (n, 2), device='cuda')
    m = ((g >= lo[:, :1]) & (g < hi[:, :1]))[:, :, None] & ((g >= lo[:, 1:]) & (g < hi[:, 1:]))[:, None, :]
    m = (m & (torch.rand(n, device='cuda') < share)[:, None, None])[:, None]
    return torch.where(m, x[o], x), torch.where(m, xo[o], xo)


def soft_ce(logits, t, seen, smooth=.1):
    """summed cross-entropy with label smoothing over the classes seen so far"""
    q = logits.masked_fill(~seen, -1e4).log_softmax(1)
    return (-(1 - smooth) * q.gather(1, t[:, None])[:, 0] - smooth * q[:, seen].mean(1)).sum()


@torch.no_grad()
def cluster(x, k, w=None, rounds=15):
    """k-means on the GPU -> the cluster of every row"""
    k, w = min(k, len(x)), torch.ones(len(x), device=x.device) if w is None else w
    x = (x - x.mean(0)) / x.std(0, correction=0).clamp(min=1e-4)
    c = x[torch.randperm(len(x), device=x.device)[:k]]
    for _ in range(rounds):
        at = torch.cdist(x, c).argmin(1)
        n = torch.zeros(k, device=x.device).index_add_(0, at, w)
        c = torch.where(n[:, None] > 0, torch.zeros_like(c).index_add_(0, at, x * w[:, None]) / n.clamp(min=1e-6)[:, None], c)
    return at


class GridCones:
    def __init__(self):
        self.g, self.n = {}, {}                                   # class -> (k, C, 7, 7) averages, (k,) boxes behind each

    @torch.no_grad()
    def average(self, X, y):
        """today's boxes -> averages, their classes, their counts, and the average every box belongs to"""
        own, G, C, N = torch.zeros(len(y), dtype=torch.long, device='cuda'), [], [], []
        for c in y.unique().tolist():
            i = (y == c).nonzero()[:, 0]
            x = pick(X, 0, i)
            at = cluster(mean_max(x), PATTERNS)
            for j in at.unique().tolist():
                own[i[at == j]] = len(G)
                G.append(x[at == j].mean(0)), C.append(c), N.append(int((at == j).sum()))
        return torch.stack(G), torch.tensor(C, device='cuda'), torch.tensor(N, device='cuda').float(), own

    @torch.no_grad()
    def write(self, G, C, N):
        for c in C.unique().tolist():
            g, n = G[C == c], N[C == c]
            if c in self.g:                                       # a class that returns: old and new averages are merged
                g, n = torch.cat([self.g[c], g]), torch.cat([self.n[c], n])
                at = cluster(mean_max(g), PATTERNS, n)
                u = at.unique()
                g, n = torch.stack([(g[at == j] * n[at == j][:, None, None, None]).sum(0) / n[at == j].sum() for j in u]), torch.stack([n[at == j].sum() for j in u])
            self.g[c], self.n[c] = g, n
        self.compress()

    @torch.no_grad()
    def compress(self):
        names = list(self.g)
        x = torch.cat([self.g[c].flatten(1) for c in names]).float()
        if len(x) <= RANK:
            return
        shape, mid = self.g[names[0]].shape[1:], x.mean(0)
        v = torch.linalg.eigh((x - mid) @ (x - mid).T)[1][:, -RANK:]
        x = v @ (v.T @ (x - mid)) + mid
        self.g = {c: q.view(-1, *shape) for c, q in zip(names, x.split([len(self.g[c]) for c in names]))}

    @torch.no_grad()
    def moved(self, Xo, X):
        """where the averages are in the new detector: one linear map old cell -> new cell"""
        k = torch.randperm(X.shape[1])[:3000].cuda()
        rows = lambda x: x.permute(0, 2, 3, 1).flatten(0, 2).double().cpu()
        A, b = (v.float().cuda() for v in linear(rows(pick(Xo, 0, k)), rows(pick(X, 0, k))))
        return {c: torch.einsum('ncij,cd->ndij', g, A) + b[None, :, None, None] for c, g in self.g.items()}

    def numbers(self):
        """how many numbers have to be stored"""
        m, size = sum(len(g) for g in self.g.values()), next(iter(self.g.values()))[0].numel()
        return m * size if m <= RANK else m * RANK + (RANK + 1) * size


def fit_head(X, Xo, Y, head, old_head, last, grids, steps, n_classes):
    """trains the head in place; returns pairs (as the old detector + head, as the new) of imagined old boxes for the map of the cones"""
    V, n = X.shape[:2]
    G, GC, GN, own = grids.average(X, Y)
    seen = torch.zeros(n_classes, dtype=torch.bool, device='cuda')
    seen[Y] = True
    rehearse = old_head is not None
    if rehearse:
        old_head.eval()
        old, new = grids.g, grids.moved(Xo, X)
        Go = torch.stack([pick(Xo, 0, (own == j).nonzero()[:, 0]).mean(0) for j in range(len(G))])
        O, On = torch.cat([old[c] for c in sorted(old)]), torch.cat([new[c] for c in sorted(old)])
        Oc = torch.cat([torch.full((len(old[c]),), c) for c in sorted(old)]).cuda()
        flat = torch.cat([grids.n[c] / grids.n[c].sum() for c in sorted(old)])
        often = flat * torch.where(torch.isin(Oc, Y), .1, 1.)     # classes without a box today need it most
        seen[Oc] = True
        grids.g = new

        def imagined(i, r):
            return O[i] + pick(Xo, 0, r) - Go[own[r]], On[i] + pick(X, 0, r) - G[own[r]]
    opt = torch.optim.AdamW([*head.parameters(), *last.parameters()], 2e-3, weight_decay=.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    p = 1 / torch.bincount(Y, minlength=n_classes).float()[Y].sqrt()
    head.train()
    for _ in range(steps):
        k, v, loss = torch.multinomial(p, 512, replacement=True), torch.randint(V, (512,), device='cuda'), 0.
        with torch.autocast('cuda', torch.bfloat16):
            f = head(pick(X, v, k)).float()
        ce, count = soft_ce(last(f), Y[k], seen), 512
        if rehearse:
            i = torch.multinomial(often, 512, replacement=True)
            zo, zn = imagined(i, torch.multinomial(p, 512, replacement=True))
            flip = (torch.rand(512, device='cuda') < .5)[:, None, None, None]
            zn, zo = covered(torch.where(flip, zn.flip(3), zn), torch.where(flip, zo.flip(3), zo), .5)
            with torch.autocast('cuda', torch.bfloat16):
                fn = head(zn).float()
                with torch.no_grad():
                    was, fo = old_head(pick(Xo, v, k)).float(), old_head(zo).float()
            unit = was.var(0).clamp(min=1e-4)
            loss = 5. * ((f - was).pow(2).mean(0) / unit).mean() + 2. * ((fn - fo).pow(2).mean(0) / unit).mean()
            ce, count = ce + soft_ce(last(fn), Oc[i], seen), 1024
        loss = loss + ce / count
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 5.)
        opt.step()
        plan.step()
    head.eval()
    pairs = None
    if rehearse:
        rows = []
        with torch.no_grad():
            for _ in range(8):
                zo, zn = imagined(torch.multinomial(flat, 512, replacement=True), torch.randint(n, (512,), device='cuda'))
                rows.append([torch.cat([h(z), mean_max(z)], 1).cpu().double() for h, z in ((old_head, zo), (head, zn))])
        pairs = [torch.cat(v) for v in zip(*rows)]
    grids.write(G, GC, GN)
    return pairs


@torch.no_grad()
def features(head, X):
    """the head's numbers beside the box average"""
    head.eval()
    return torch.cat([torch.cat([head(c), mean_max(c)], 1).cpu() for c in (b.cuda().float() for b in X.split(2048))]).double()


def part(m, s):
    """the cones restricted to some of their numbers"""
    o = ConeMemory()
    o.means, o.rays = {c: v[s] for c, v in m.means.items()}, {c: v[:, s] for c, v in m.rays.items()}
    o.counts, o.weights, o.scatter = m.counts, m.weights, m.scatter[s][:, s]
    return o


class GridConeNative(ConeNative):
    def __init__(self, args, data):
        super().__init__(args, data)
        self.n, self.head, self.last, self.grids, self.cones, self.few = len(data.classes), None, nn.Linear(DIM, len(data.classes)).cuda(), GridCones(), ConeMemory(), True

    def incremental_train(self):
        super().incremental_train()
        state = os.path.join(self.args['log_dir'], f'head_task{self.t + 1}.pt')
        if os.path.exists(state):
            q = torch.load(state, map_location='cuda', weights_only=False)
            self.head = self.head or GridHead(q['channels']).cuda()
            self.head.load_state_dict(q['head']), self.last.load_state_dict(q['last'])
            self.head.eval()
            self.grids.g, self.grids.n, self.few = q['g'], q['n'], q['few']
            self.cones.__dict__.update({k: ({c: r.cpu() if torch.is_tensor(r) else r for c, r in v.items()} if isinstance(v, dict) else v.cpu() if torch.is_tensor(v) else v) for k, v in q['cones'].items()})
            logging.info(f'task {self.t + 1}: head and grid cones found')
            return
        clock, items = time.time(), [x for x in self.train_items if x[1]]
        total = sum(len(b) for _, b in items)
        if total > MANY:                                          # the cells of all boxes would not fit into main memory: a random part of the pictures
            order = np.random.default_rng(self.t).permutation(len(items))
            upto = int(np.searchsorted(np.cumsum([len(items[i][1]) for i in order]), MANY))
            items = [items[i] for i in np.sort(order[:upto])]
            logging.info(f'task {self.t + 1}: the head reads {len(items)} pictures, {sum(len(b) for _, b in items)} of {total} boxes')
        nets = [self.network(w) for w in (self.weights, self.previous) if w]
        X, *Xo = cells_of(nets, [(p, np.array([v[1:] for v in b])) for p, b in items], self.args['image_size'])
        Xo, y = Xo[0] if Xo else None, np.array([v[0] for _, b in items for v in b])
        if X.numel() * 2 * len(nets) < 3 * 2 ** 30:
            X, Xo = X.cuda(), None if Xo is None else Xo.cuda()
        self.few, read = len(y) < FEW, time.time() - clock
        old = copy.deepcopy(self.head)
        self.head = self.head or GridHead(X.shape[2]).cuda()
        steps = (500 if old is None else 300) if self.few else (2000 if old is None else 1000)
        pairs = fit_head(X, Xo, torch.from_numpy(y).cuda(), self.head, old, self.last, self.grids, steps, self.n)
        f = features(self.head, X[0])
        if old is not None:
            g = features(old, Xo[0])
            weight = torch.cat([torch.full((len(v),), .5 / len(v), dtype=torch.double) for v in (g, pairs[0])])
            self.cones.move(*linear(torch.cat([g, pairs[0]]), torch.cat([f, pairs[1]]), weight))
        self.cones.write(f, y)
        torch.save(dict(head=self.head.state_dict(), last=self.last.state_dict(), g=self.grids.g, n=self.grids.n, cones=self.cones.__dict__, channels=X.shape[2], few=self.few), state)
        previous = state.replace(f'task{self.t + 1}.pt', f'task{self.t - 1}.pt')
        if os.path.exists(previous):                              # only the last two are needed to go on after a stop
            os.remove(previous)
        numbers = self.grids.numbers() + sum(r[:, :DIM].size for r in self.cones.rays.values()) + DIM * (len(self.cones.means) + DIM)
        logging.info(f'task {self.t + 1}: head on {len(y)} boxes, {steps} steps, {time.time() - clock:.0f} s ({read:.0f} s to read the pictures); '
                     f'{sum(q.numel() for q in self.head.parameters()) / 1e6:.2f} M weights, cones and grid cones {2 * numbers / 2 ** 20:.1f} MB in half precision')

    def eval_task(self):
        """grid_head: the head's cones; grid_both: together with the box-average cones of the main memory, which moved with the detector's training; fused: those alone"""
        seen, test = [c for c in self.data.seen(self.t) if c in self.cones.means], self.data.test
        self.head.eval()
        found, reader, f, box = predict(self.model, test, self.args), Cells(self.network(self.weights)), [], []
        for x, b in torch.utils.data.DataLoader(Boxes([(p, q[:, 1:5]) for (p, _), q in zip(test, found)], self.args['image_size']), 1, num_workers=6, collate_fn=lambda v: v[0]):
            if len(b):
                c = reader(x[None].cuda(), [b.float().cuda()])
                f.append(self.head(c).detach().cpu())
                box.append(torch.cat([mean_max(v) for v in c.split([reader.store[i].shape[1] for i in LAYERS], 1)], 1).cpu())   # layer by layer, the order of the main memory
        reader.close()
        ph, pb = part(self.cones, slice(0, DIM)).probabilities(torch.cat(f).double(), seen)['fused'], self.memory.probabilities(torch.cat(box).double(), seen)['fused']
        both = np.sqrt(ph * pb)
        out = {k: self.score(name_boxes(found, p, seen)) for k, p in dict(fused=pb, grid_head=ph, grid_both=both / both.sum(1, keepdims=True)).items()}
        out['grid'] = out['grid_both' if self.few else 'grid_head']
        objects = [np.c_[np.zeros(len(g)), g[:, 1:]] for g in (g[np.isin(g[:, 0], seen)] for g in self.data.ground_truth)]
        out['boxes_only'] = {k: v for k, v in score(found, objects, [[0]]).items() if k != 'mAP50_by_task'}
        return out
