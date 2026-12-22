"""Which data lets the map (detector T-1 -> T) carry old cones? CPU.  python scripts/native_map_test.py <run dir> <T>"""
import os, sys
sys.argv, keep = sys.argv[:1] + [sys.argv[1], sys.argv[2]], sys.argv
exec(open('scripts/native_diagnose.py').read().split("test, ytest = pick")[0].replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", "'.'"))
test, ytest = pick(data.test, 500)
old, new = net(T - 1), net(T)
ftest, seen = feats(new, test), data.seen(T - 1)
k = np.isin(ytest, seen)
it, y = pick(data.task_images(T - 1)[0], 600)
fn, fo = feats(new, it), feats(old, it)
rb = lambda n, lo, hi: (lambda a, s: np.c_[a, a + s])(rng.uniform(0, 1 - hi, (n, 2)), rng.uniform(lo, hi, (n, 2)))
rand = [(p, rb(24, .05, .5)) for p, _ in it[:300]]
rn, ro = feats(new, rand), feats(old, rand)
oit = [pick(data.task_images(t)[0], 300) for t in range(T - 1)]
on, oo = (torch.cat([feats(m, i) for i, _ in oit]) for m in (new, old))
dims = [128, 128, 256, 256]


def fit(u, v, w=None):
    A, b, at = [], [], 0
    for d in dims:
        x, z = u[:, at:at + d].double(), v[:, at:at + d].double()
        if w is not None:
            ww = (w / w.sum()).double()[:, None]
            mu, mv = (ww * x).sum(0), (ww * z).sum(0)
            s = ((ww * (x - mu) ** 2).sum(0)).sqrt().clamp(min=1e-6)
            a = (x - mu) / s
            W = torch.linalg.solve(a.T @ (ww * a) + .01 * torch.eye(d, dtype=torch.double), a.T @ (ww * (z - mv)))
            Ai = W / s[:, None]
            A.append(Ai), b.append(mv - mu @ Ai)
        else:
            Ai, bi = cn.linear(x, z)
            A.append(Ai), b.append(bi)
        at += d
    return torch.block_diag(*A), torch.cat(b)


def go(name, A, b):
    m = memory(T - 1)
    if A is not None:
        m.move(A, b)
    m.write(fn, y)
    print(f'{name:<44}', accuracy(m, ftest[k], ytest[k], seen)['fused'], flush=True)


m0 = memory(T - 1)
s = m0.spread()
P = torch.linalg.inv(.7 * m0.scatter / sum(m0.counts.values()) / s[:, None] / s + .3 * torch.eye(len(s), dtype=torch.double))
def near(f):                                    # closeness to the nearest old class mean, in the metric of the memory
    q, M = f.double() / s, torch.stack(list(m0.means.values())) / s
    d = torch.stack([(((q - c) @ P) * (q - c)).sum(1) for c in M], 1).min(1).values
    return d
go('not moved', None, None)
go('labelled boxes + random (as in the run)', *fit(torch.cat([fo, ro[:2400]]), torch.cat([fn, rn[:2400]])))
go('labelled boxes only', *fit(fo, fn))
go('random regions only (7200)', *fit(ro, rn))
allo, alln = torch.cat([fo, ro]), torch.cat([fn, rn])
d = near(allo)
for q in (.5, .2):
    kk = d <= d.quantile(q)
    go(f'the {int(100 * q)} % of regions nearest to old cones', *fit(allo[kk], alln[kk]))
for tau in (1., 4.):
    go(f'all regions, weighted by closeness (t={tau})', *fit(allo, alln, torch.softmax(-d / d.std() * tau, 0)))
go('old images (not allowed)', *fit(oo, on))
rebuilt = cn.ConeMemory()
[rebuilt.write(on[sum(len(v) for _, v in oit[:t]):sum(len(v) for _, v in oit[:t + 1])], oit[t][1]) for t in range(T - 1)]
rebuilt.write(fn, y)
print('rebuilt from old images (not allowed)       ', accuracy(rebuilt, ftest[k], ytest[k], seen)['fused'])
