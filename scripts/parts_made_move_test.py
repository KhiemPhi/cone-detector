"""Move every recipe by what its own made images do between the previous and the present detector. CPU.
python scripts/parts_made_move_test.py <run dir> <task> <cpu copy of cone_parts.py> [made per class]"""
import sys, importlib.util
run, T, cpu = sys.argv[1], int(sys.argv[2]), sys.argv[3]
per = int(sys.argv[4]) if len(sys.argv) > 4 else 8
sys.argv = ['x', run, str(T)]
src = open('scripts/parts_diagnose.py').read().split("test, ytest = pick(data.test, 600)")[0]
d = {'__file__': 'scripts/parts_diagnose.py', '__name__': 'diag'}
exec(compile(src, 'diag', 'exec'), d)
np, torch, F, data, net, parts, cn, memory = d['np'], d['torch'], d['F'], d['data'], d['net'], d['parts'], d['cn'], d['memory']
spec = importlib.util.spec_from_file_location('cpc', cpu); cpc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cpc)
torch.set_num_threads(16)
z = torch.load(f'{run}/move_test_task{T}.pt', weights_only=False)
f, g, u, v, y, ytest = z['f'], z['g'], z['u'], z['v'], z['y'], z['ytest']
seen = data.seen(T - 1)
now, old = net(T), net(T - 1)
pnow, pold = parts(T, now), parts(T - 1, old)
for p in list(old.parameters()) + list(now.parameters()) + list(pold.parameters()) + list(pnow.parameters()):
    p.requires_grad_(False)
torch.manual_seed(0)
m0 = memory(T - 1)
imgs, cls = cpc.make_images(old, pold, m0, per, 200)
box = torch.tensor(cn.MADE_BOX) * cn.MADE_SIZE
@torch.no_grad()
def central(n, p):
    store, out = {}, []
    hooks = cpc.hooked(n, store)
    for x in imgs.split(32):
        n(x.float() / 255)
        out.append(p(cpc.grids(store, cpc.rois_of(box[None, None].expand(len(x), 1, 4)), cn.MADE_SIZE))[0])
    [h.remove() for h in hooks]
    return torch.cat(out).double()
a, b = central(old, pold), central(now, pnow)
torch.save(dict(a=a, b=b, cls=cls), f'{run}/made_move_task{T}.pt')
print('made images: change of their description', round(float((b - a).pow(2).sum() / a.pow(2).sum()), 4), ' real new boxes:', round(float((v - u).pow(2).sum() / u.pow(2).sum()), 4))
def report(name, m):
    out = []
    for t in range(T):
        cl = data.tasks[t]; kk = np.isin(ytest, cl)
        p = np.array(seen)[m.probabilities(f[kk], seen)['fused'].argmax(1)]
        out.append(round(100 * float(np.mean([(p == ytest[kk])[ytest[kk] == c].mean() for c in cl if (ytest == c).any()])), 1))
    print(f'{name:52s}', out, round(float(np.mean(out)), 1), ' old tasks', round(float(np.mean(out[:-1])), 1))
gain = (((u - u.mean(0)) * (v - v.mean(0))).sum(0) / (u - u.mean(0)).pow(2).sum(0).clamp(min=1e-9))
gain = torch.where(u.std(0) > 1e-6, gain.clamp(.5, 2.), torch.ones_like(gain))
def base():
    m = memory(T - 1); m.move(torch.diag(gain), v.mean(0) - gain * u.mean(0)); return m
def finish(m):
    m.write(v.float(), y); return m
report('gain and offset per part (real new boxes)', finish(base()))
for w in (.5, 1.):
    m = memory(T - 1)
    for c in m.means:
        dlt = (b - a)[cls == c].mean(0)
        m.means[c] = m.means[c] + w * dlt; m.rays[c] = m.rays[c] + w * dlt.numpy()
    report(f'each recipe by its own made images, weight {w}', finish(m))
    m = base()
    for c in m.means:
        dlt = (b - (a * gain + v.mean(0) - gain * u.mean(0)))[cls == c].mean(0)
        m.means[c] = m.means[c] + w * dlt; m.rays[c] = m.rays[c] + w * dlt.numpy()
    report(f'gain and offset, then own made images, weight {w}', finish(m))
m = memory(T - 1); dlt = (b - a).mean(0)
m.move(torch.eye(len(dlt), dtype=dlt.dtype), dlt); report('offset from all made images', finish(m))
U, V = torch.cat([u, a]), torch.cat([v, b])
wgt = torch.cat([torch.full((len(u),), .5 / len(u)), torch.full((len(a),), .5 / len(a))]).double()
mu, mv = (wgt[:, None] * U).sum(0), (wgt[:, None] * V).sum(0)
gn = ((wgt[:, None] * (U - mu) * (V - mv)).sum(0) / (wgt[:, None] * (U - mu).pow(2)).sum(0).clamp(min=1e-9)).clamp(.5, 2.)
m = memory(T - 1); m.move(torch.diag(gn), mv - gn * mu); report('gain and offset from new boxes and made images', finish(m))
A, bb = cn.linear(U, V, wgt)
m = memory(T - 1); m.move(A, bb); report('full ridge map from new boxes and made images', finish(m))
