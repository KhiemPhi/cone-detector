"""Is the confusion between tasks in the features or in the recipes? CPU.   python scripts/parts_ceiling_test.py <run dir> <task>
With real training boxes of every seen task under the present detector (not allowed: a yardstick), name test boxes with
  recipes (LDA on means + rays)   /   a linear classifier   /   a small MLP   /   nearest neighbours"""
import sys, runpy
run, T = sys.argv[1], int(sys.argv[2])
sys.argv = ['x', run, str(T)]
import builtins
src = open('scripts/parts_diagnose.py').read().split("test, ytest = pick(data.test, 600)")[0]
d = {'__file__': 'scripts/parts_diagnose.py', '__name__': 'diag'}
exec(compile(src, 'diag', 'exec'), d)
np, torch, F, data, feats, pick, net, parts, cn = d['np'], d['torch'], d['F'], d['data'], d['feats'], d['pick'], d['net'], d['parts'], d['cn']
now = net(T); pnow = parts(T, now)
test, ytest = pick(data.test, 900)
seen = data.seen(T - 1)
k = np.isin(ytest, seen)
ft, rt = feats(now, pnow, test)
A, B, Y = [], [], []
for t in range(T):
    it, y = pick(data.task_images(t)[0], 500)
    a, b = feats(now, pnow, it)
    A.append(a), B.append(b), Y.append(y)
A, B, Y = torch.cat(A), torch.cat(B), np.concatenate(Y)
torch.save(dict(A=A, B=B, Y=Y, ft=ft, rt=rt, ytest=ytest, k=k, seen=seen, tasks=data.tasks[:T]), f'{run}/ceiling_task{T}.pt')
idx = {c: i for i, c in enumerate(seen)}
yy, yt = torch.tensor([idx[c] for c in Y]), ytest[k]
def report(name, pred):
    p = np.array(seen)[pred]
    out = [round(100 * float(np.mean([(p == yt)[yt == c].mean() for c in data.tasks[t] if (yt == c).any()])), 1) for t in range(T)]
    print(f'{name:34s}', out, round(float(np.mean(out)), 1))
for name, X, Xt in [('parts', A, ft[k]), ('raw', B, rt[k])]:
    m = cn.ConeMemory(); m.write(X, Y)
    report(name + ': recipes', m.probabilities(Xt, seen)['fused'].argmax(1))
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-4)
    x, xt = ((X - mu) / sd).float(), ((Xt - mu) / sd).float()
    for kind in ('linear', 'mlp'):
        torch.manual_seed(0)
        f = torch.nn.Linear(x.shape[1], len(seen)) if kind == 'linear' else torch.nn.Sequential(torch.nn.Linear(x.shape[1], 512), torch.nn.ReLU(), torch.nn.Dropout(.5), torch.nn.Linear(512, len(seen)))
        opt = torch.optim.AdamW(f.parameters(), 1e-3, weight_decay=.05)
        for e in range(60):
            f.train()
            for b in torch.randperm(len(x)).split(128):
                loss = F.cross_entropy(f(x[b] + .1 * torch.randn_like(x[b])), yy[b]); opt.zero_grad(); loss.backward(); opt.step()
        f.eval()
        report(f'{name}: {kind} classifier', f(xt).argmax(1).numpy())
    c = F.normalize(xt, dim=1) @ F.normalize(x, dim=1).T
    top = c.topk(5, 1).indices
    report(name + ': 5 nearest neighbours', torch.mode(yy[top], 1).values.numpy())
