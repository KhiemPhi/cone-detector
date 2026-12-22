"""Test bench for class regions on cached crop features (scripts/cache_crop_features.py): which one tells a new class from a known one?

The stream is replayed task by task. A class keeps only its summary; a returning class merges old summary and new boxes.
Summaries (K vectors per class)
  kmeans    weighted k-means centres
  mixture   multi-prototype: centres of a soft mixture (EM, shared width), all prototypes vote
  subspace  affine principal subspace (mean + K - 1 directions)
  linear    linear principal subspace through the origin (K directions)
  cone      rays; a box is compared with the filled region between the rays (non-negative mix), not with the nearest ray
            select 'kmeans': rays are k-means centres, pushed away from the class mean by `widen`
            select 'extreme': greedily the box that the current region explains worst
All use the same feature map (identity or whitening by the pooled within-class scatter) and the same background term:
  score = min over classes of the squared distance to the region - beta x squared Mahalanobis distance to the mean of all features
"""
import numpy as np
import torch
import torch.nn.functional as F

DEV = 'cuda'


def pad(groups):
    """[(points, weights)] -> (C, M, D), (C, M)"""
    m = max(len(p) for p, _ in groups)
    X = torch.zeros(len(groups), m, groups[0][0].shape[1], device=DEV)
    W = torch.zeros(len(groups), m, device=DEV)
    for i, (p, w) in enumerate(groups):
        X[i, :len(p)], W[i, :len(p)] = p, w
    return X, W


def sqdist(a, b):
    return (a.pow(2).sum(-1)[..., :, None] + b.pow(2).sum(-1)[..., None, :] - 2 * a @ b.transpose(-1, -2)).clamp(min=0)


def kmeans(X, W, k, seed=0, steps=25, starts=3):
    """batched weighted k-means -> centres (C, k, D), weights (C, k) (0: unused)"""
    g, best = torch.Generator(DEV).manual_seed(seed), None
    C, M, D = X.shape
    for _ in range(starts):
        c = X.gather(1, torch.multinomial(W, 1, generator=g)[..., None].expand(-1, -1, D))
        near = sqdist(X, c)[..., 0]
        for _ in range(1, k):
            j = torch.multinomial(W * near + 1e-12 * W, 1, generator=g)
            new = X.gather(1, j[..., None].expand(-1, -1, D))
            c, near = torch.cat([c, new], 1), torch.minimum(near, sqdist(X, new)[..., 0])
        for _ in range(steps):
            d, a = sqdist(X, c).min(2)
            R = F.one_hot(a, k).float() * W[..., None]
            n = R.sum(1)
            c = torch.where(n[..., None] > 0, R.transpose(1, 2) @ X / n[..., None].clamp(min=1e-9), c)
        d, a = sqdist(X, c).min(2)
        cost, n = (d * W).sum(1), (F.one_hot(a, k).float() * W[..., None]).sum(1)
        if best is None:
            best = [cost, c, n]
        else:
            better = cost < best[0]
            best = [torch.where(better, cost, best[0]), torch.where(better[:, None, None], c, best[1]), torch.where(better[:, None], n, best[2])]
    return best[1], best[2]


def mixture(X, W, k, seed=0, steps=25):
    c, n = kmeans(X, W, k, seed, starts=1)
    s = ((sqdist(X, c).min(2).values * W).sum(1) / W.sum(1)).clamp(min=1e-6)
    for _ in range(steps):
        d = sqdist(X, c)
        R = torch.softmax(-d / s[:, None, None] * 4 + torch.log(n + 1e-9)[:, None], 2) * W[..., None]
        n = R.sum(1)
        c = R.transpose(1, 2) @ X / n[..., None].clamp(min=1e-9)
        s = ((R * d).sum((1, 2)) / W.sum(1)).clamp(min=1e-6)
    return c, n


def to_simplex(v):
    u, _ = v.sort(-1, descending=True)
    c = u.cumsum(-1) - 1
    i = torch.arange(1, v.shape[-1] + 1, device=v.device)
    rho = (u - c / i > 0).sum(-1, keepdim=True).clamp(min=1)
    return (v - c.gather(-1, rho - 1) / rho).clamp(min=0)


def mix(H, b, used, hull=True, ridge=0., steps=60):
    """min over a >= 0 (hull: sum a = 1) of a'Ha - 2a'b + ridge |a|^2; H (C, k, k), b (C, N, k), used (C, k) -> a"""
    H = H + ridge * torch.eye(H.shape[-1], device=H.device)
    L = torch.linalg.eigvalsh(H)[:, -1].clamp(min=1e-9)[:, None, None]
    off = (~used)[:, None]
    project = (lambda v: to_simplex(v.masked_fill(off, -1e9))) if hull else (lambda v: v.clamp(min=0).masked_fill(off, 0))
    a = project(b / H.diagonal(dim1=1, dim2=2)[:, None].clamp(min=1e-9) if not hull else (2 * b - H.diagonal(dim1=1, dim2=2)[:, None]) * 1e3)
    y, t = a, 1.
    for _ in range(steps):
        new = project(y - (y @ H - b) / L)
        t2 = (1 + (1 + 4 * t * t) ** .5) / 2
        y, a, t = new + (t - 1) / t2 * (new - a), new, t2
    return a


def mix_distance(q, R, used, hull, ridge, steps=60):
    """squared distance of q (N, D) to the filled region of every class, rays R (C, k, D) -> (N, C)"""
    H, b = R @ R.transpose(1, 2), (q @ R.transpose(1, 2))
    a = mix(H, b, used, hull, ridge, steps)
    return (q.pow(2).sum(1) + ((a @ H) * a).sum(2) - 2 * (a * b).sum(2)).clamp(min=0).T


def extreme(X, W, k, trim=.98):
    """rays: the box nearest to the class mean, then k - 1 times the box worst explained by the region so far (worst `trim` quantile: outliers)"""
    C, M, D = X.shape
    mean = (X * W[..., None]).sum(1) / W.sum(1, keepdim=True)
    far = torch.where(W > 0, sqdist(X, mean[:, None])[..., 0], torch.inf)
    pick = [far.argmin(1)]
    for _ in range(k - 1):
        j = torch.stack(pick, 1)
        R = X.gather(1, j[..., None].expand(-1, -1, D))
        H, b = R @ R.transpose(1, 2), X @ R.transpose(1, 2)
        a = mix(H, b, torch.ones(C, j.shape[1], dtype=torch.bool, device=DEV), steps=30)
        d = X.pow(2).sum(2) + ((a @ H) * a).sum(2) - 2 * (a * b).sum(2)
        d = torch.where(W > 0, d, -torch.inf)
        order, n = d.sort(1, descending=True).indices, (W > 0).sum(1)
        pick.append(order.gather(1, ((1 - trim) * n).long()[:, None])[:, 0])
    R = X.gather(1, torch.stack(pick, 1)[..., None].expand(-1, -1, D))
    near = sqdist(X, R).argmin(2)
    return R, (F.one_hot(near, k).float() * W[..., None]).sum(1).clamp(min=1e-3)


class Shared:
    """what every summary may use: class means and counts, pooled within-class scatter, scatter of everything"""
    def __init__(self, d):
        self.mean, self.count, self.spread = {}, {}, {}             # spread: sum of squared distances to the class mean
        self.within, self.outer, self.sum, self.n = torch.zeros(d, d, device=DEV).double(), torch.zeros(d, d, device=DEV).double(), torch.zeros(d, device=DEV).double(), 0

    def write(self, x, y):
        x = x.double()
        self.outer += x.T @ x
        self.sum += x.sum(0)
        self.n += len(x)
        for c in y.unique().tolist():
            z = x[y == c]
            m, n = z.mean(0), len(z)
            v = float((z - m).pow(2).sum())
            self.within += (z - m).T @ (z - m)
            if c in self.mean:
                m0, n0 = self.mean[c], self.count[c]
                self.within += n0 * n / (n0 + n) * torch.outer(m - m0, m - m0)
                v += self.spread[c] + n0 * n / (n0 + n) * float((m - m0).pow(2).sum())
                m, n = (n0 * m0 + n * m) / (n0 + n), n0 + n
            self.mean[c], self.count[c], self.spread[c] = m, n, v

    def freeze(self):
        """(global mean, within-class covariance, total covariance)"""
        m = self.sum / self.n
        return m.clone(), self.within / self.n, self.outer / self.n - torch.outer(m, m), dict(self.spread), dict(self.count)


_roots = {}


def root_inverse(S, s):
    """(shrunk S) ^ -1/2; the decomposition is kept, since shrinkage only moves the eigenvalues"""
    key = (float(S.trace()), float(S[0].sum()), float(S[-1].sum()))
    if key not in _roots:
        _roots[key] = torch.linalg.eigh(S)
    v, U = _roots[key]
    return (U * ((1 - s) * v + s * v.mean()).clamp(min=1e-12).rsqrt()) @ U.T


class Summary:
    def __init__(self, kind, k, select='kmeans'):
        self.kind, self.k, self.select, self.store = kind, k, select, {}

    def write(self, x, y):
        classes = y.unique().tolist()
        if self.kind in ('subspace', 'linear'):
            for c in classes:
                self._principal(c, x[y == c])
            return
        groups = []
        for c in classes:
            z = x[y == c]
            p, w = z, torch.ones(len(z), device=DEV)
            if c in self.store:
                r, v = self.store[c]
                p, w = torch.cat([r, p]), torch.cat([v, w])
            groups.append((p, w))
        make = dict(kmeans=kmeans, mixture=mixture, cone=extreme if self.select == 'extreme' else kmeans)[self.kind]
        for k in range(0, len(groups), 32):
            R, n = make(*pad(groups[k:k + 32]), self.k)
            for c, r, v in zip(classes[k:k + 32], R, n):
                self.store[c] = (r[v > 0].clone(), v[v > 0].clone())

    def _principal(self, c, z):
        m, n, rows = z.mean(0), len(z), []
        if self.kind == 'linear':
            rows = [z] + ([self.store[c][0]] if c in self.store else [])
        elif c in self.store:
            V, m0, n0 = self.store[c]
            rows = [z - m, V, (n0 * n / (n0 + n)) ** .5 * (m - m0)[None]]
            m, n = (n0 * m0 + n * m) / (n0 + n), n0 + n
        else:
            rows = [z - m]
        _, s, V = torch.linalg.svd(torch.cat(rows), full_matrices=False)
        k = self.k if self.kind == 'linear' else self.k - 1
        self.store[c] = (s[:k, None] * V[:k], m, n)


def distances(summary, shared, q, classes, space='white', shrink=.3, widen=1., hull=True, ridge=0., temperature=1., centre=True, unit=False):
    """(N, C) squared distance to the region of every class"""
    mean, within = shared[:2]
    T = root_inverse(within, shrink).float() if space == 'white' else None
    origin = mean.float() if centre else torch.zeros_like(mean).float()
    def f(v, shift=True):
        v = (v - origin) if shift else v
        v = v @ T if T is not None else v
        return F.normalize(v, dim=-1) if unit and shift else v            # unit: only the direction counts, regions become true cones
    z = f(q)
    if summary.kind in ('subspace', 'linear'):
        out = []
        for c in classes:
            V, m, _ = summary.store[c]
            d = z - f(m[None]) if summary.kind == 'subspace' else (q @ T if T is not None else q)
            if len(V):
                B = f(V, False)
                B = torch.linalg.svd(B, full_matrices=False).Vh[:len(V)]
                out.append(d.pow(2).sum(1) - (d @ B.T).pow(2).sum(1))
            else:
                out.append(d.pow(2).sum(1))
        return torch.stack(out, 1).clamp(min=0)
    R, n = pad([summary.store[c] for c in classes])
    used, Z = n > 0, f(R)
    Z = Z * used[..., None]
    if summary.kind == 'cone':
        if widen != 1:
            m = (Z * n[..., None]).sum(1, keepdim=True) / n.sum(1)[:, None, None]
            Z = m + widen * (Z - m)
        Z = Z * used[..., None]
        size = float(Z[used].pow(2).sum(1).mean())
        return torch.cat([mix_distance(part, Z, used, hull, ridge * size) for part in z.split(4000)])
    d = torch.stack([sqdist(z, Z[i]).masked_fill(~used[i], torch.inf) for i in range(len(classes))], 1)
    if summary.kind == 'mixture':
        w = torch.log(n / n.sum(1, keepdim=True) + 1e-30)
        return -2 * temperature * torch.logsumexp(-d / (2 * temperature) + w, 2)
    return d.min(2).values


def widths(shared, classes, prior=50.):
    """variance of every class relative to the pooled one, small classes drawn to 1"""
    spread, count = shared[3:]
    pooled = sum(spread.values()) / sum(count.values())
    return torch.tensor([(spread[c] / pooled + prior) / (count[c] + prior) for c in classes], device=DEV)


def background(shared, q, shrink=.3):
    mean, total = shared[0], shared[2]
    return ((q - mean.float()) @ root_inverse(total, shrink).float()).pow(2).sum(1)


def auroc(score, positive):
    """ties get half credit"""
    _, inverse, count = torch.unique(score.double(), return_inverse=True, return_counts=True)
    rank = (count.cumsum(0).double() - (count.double() - 1) / 2)[inverse]
    p, n = int(positive.sum()), int((~positive).sum())
    return float((rank[positive].sum() - p * (p + 1) / 2) / (p * n)) * 100


def caught(score, positive, false_alarms=.05):
    """share of the new boxes above the score that 5 % of the known boxes exceed"""
    return float((score[positive] > score[~positive].double().quantile(1 - false_alarms)).double().mean()) * 100


class Stream:
    """memory boxes and queries of one dataset. fold None: queries are the test images; else held-out recordings of the training images"""
    def __init__(self, name, fold=None, folds=4, queries=4000, per_class=None):
        d = torch.load(f'logs/novelty/cache/{name}.pt')
        x, y = d['x'], d['y']
        if fold is None:
            qx, qy = d['test_x'], d['test_y']
        else:
            ids = y[:, 2].unique().tolist()
            held = torch.tensor([ids.index(int(g)) % folds == fold for g in y[:, 2]])
            qx, qy, x, y = x[held], y[held], x[~held], y[~held]
        keep = torch.from_numpy(np.random.default_rng(0).permutation(len(qx))[:queries])
        self.q, self.qy = qx[keep].to(DEV), qy[keep, 0].to(DEV)
        self.x, self.y, self.t, self.name = x.to(DEV), y[:, 0].to(DEV), y[:, 1].to(DEV), name
        self.steps = [t for t in range(10) if t < 7]               # later tasks leave no class to come
        shared, self.shared, self.seen, self.means, self.to_mean, self.base = Shared(x.shape[1]), {}, {}, {}, {}, {}
        for t in self.steps:
            shared.write(self.x[self.t == t], self.y[self.t == t])
            self.shared[t], self.seen[t] = shared.freeze(), sorted(shared.mean)
            self.means[t] = dict(shared.mean), dict(shared.count)

    def summaries(self, steps, *a, **k):
        s, out = Summary(*a, **k), {}
        for t in self.steps[:max(steps) + 1]:
            s.write(self.x[self.t == t], self.y[self.t == t])
            if t in steps:
                c = Summary(*a, **k)
                c.store = dict(s.store)
                out[t] = c
        return out

    def evaluate(self, summary, t, betas=(.5, .65, .75, .9), soft=(0., .25, .5, .7), gap=(0., .25), base_shrink=(.15, .3, .5), **k):
        """{(beta, soft, gap, base_shrink): (AUROC, caught, named right)}

        D     = (1 - soft) x distance to the region + soft x distance to the class mean: the middle of a region is safer than its edge
        score = D of the nearest class - beta x background - gap x (D of the second class - D of the nearest): between two classes = new
        """
        classes, out = self.seen[t], {}
        region = distances(summary, self.shared[t], self.q, classes, **k)
        key = (t, k.get('shrink', .3))
        if key not in self.to_mean:
            one = Summary('kmeans', 1)
            mean, count = self.means[t]
            one.store = {c: (mean[c][None].float(), torch.ones(1, device=DEV)) for c in classes}
            self.to_mean[key] = distances(one, self.shared[t], self.q, classes, shrink=key[1])
        names = torch.tensor(classes, device=DEV)
        new = ~torch.isin(self.qy, names)
        for e in soft:
            two, arg = ((1 - e) * region + e * self.to_mean[key]).topk(2, 1, largest=False)
            named = float((names[arg[:, 0]] == self.qy)[~new].double().mean()) * 100
            for h in base_shrink:
                if (t, h) not in self.base:
                    self.base[t, h] = background(self.shared[t], self.q, h)
                for b in betas:
                    for g in gap:
                        s = two[:, 0] - b * self.base[t, h] - g * (two[:, 1] - two[:, 0])
                        out[b, e, g, h] = auroc(s, new), caught(s, new), named
        return out
