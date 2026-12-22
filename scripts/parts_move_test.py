"""Ways to move the recipes over one step, fitted on the boxes of the new task only. CPU.   python scripts/parts_move_test.py <run dir> <task>"""
import sys
run, T = sys.argv[1], int(sys.argv[2])
sys.argv = ['x', run, str(T)]
src = open('scripts/parts_diagnose.py').read().split("test, ytest = pick(data.test, 600)")[0]
d = {'__file__': 'scripts/parts_diagnose.py', '__name__': 'diag'}
exec(compile(src, 'diag', 'exec'), d)
np, torch, F, data, feats, pick, net, parts, cn, memory = d['np'], d['torch'], d['F'], d['data'], d['feats'], d['pick'], d['net'], d['parts'], d['cn'], d['memory']
now, old = net(T), net(T - 1)
pnow, pold = parts(T, now), parts(T - 1, old)
test, ytest = pick(data.test, 900)
seen = data.seen(T - 1)
k = np.isin(ytest, seen)
f, g = feats(now, pnow, test)[0], feats(old, pold, test)[0]
it, y = pick(data.task_images(T - 1)[0], 500)
u, v = feats(old, pold, it)[0].double(), feats(now, pnow, it)[0].double()
new = np.isin(ytest, data.tasks[T - 1])
torch.save(dict(f=f, g=g, u=u, v=v, y=y, ytest=ytest, k=k), f'{run}/move_test_task{T}.pt')
def report(name, m, x):
    out = []
    for t in range(T):
        cl = data.tasks[t]; kk = np.isin(ytest, cl)
        p = np.array(seen)[m.probabilities(x[kk], seen)['fused'].argmax(1)]
        out.append(round(100 * float(np.mean([(p == ytest[kk])[ytest[kk] == c].mean() for c in cl if (ytest == c).any()])), 1))
    print(f'{name:44s}', out, round(float(np.mean(out)), 1), ' old tasks', round(float(np.mean(out[:-1])), 1))
def moved(A=None, b=None):
    m = memory(T - 1)
    if A is not None:
        m.move(A, b)
    m.write(v.float(), y)
    return m
report('not moved', moved(), f)
gain = (((u - u.mean(0)) * (v - v.mean(0))).sum(0) / (u - u.mean(0)).pow(2).sum(0).clamp(min=1e-9))
gain = torch.where(u.std(0) > 1e-6, gain.clamp(.5, 2.), torch.ones_like(gain))
report('offset', moved(torch.eye(len(gain), dtype=u.dtype), (v - u).mean(0)), f)
report('gain and offset per part', moved(torch.diag(gain), v.mean(0) - gain * u.mean(0)), f)
A, b = cn.linear(u, v)
report('full ridge map', moved(A, b), f)
X, D = u - u.mean(0), (v - v.mean(0)) - (u - u.mean(0)) * gain
for lam in (.3, 1., 3., 10.):
    W = torch.linalg.solve(X.T @ X + lam * len(X) * X.var(0).mean() * torch.eye(X.shape[1], dtype=X.dtype), X.T @ D)
    A = torch.diag(gain) + W
    report(f'gain + ridge {lam} correction', moved(A, v.mean(0) - u.mean(0) @ A), f)
mix = f.clone(); mix[~new] = g[~new]
m = memory(T - 1); m.write(v.float(), y)
report('no drift (old boxes described as before)', m, mix)
re = cn.ConeMemory()
for t in range(T):
    i2, y2 = pick(data.task_images(t)[0], 300)
    re.write(feats(now, pnow, i2)[0], y2)
report('rebuilt (not allowed)', re, f)
