"""What limits naming on later frames of the surgery clips? All tasks at once, last detector: box average, cell head trained jointly, a teacher's features, and both"""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path[:0] = ['.', 'scripts']; os.environ['PROTOCOL'] = 'instrument28_inc7_timesplit,instrument28,inc7'
from cell_cache import data, some
from cell_probe import CellHead
from cell_stream import mean_max
from yolo.cone_native import ConeMemory
d = data(); q = torch.load('/dev/shm/surg/all.pt', map_location='cpu'); y = q['y'].numpy(); late = q['scene'].numpy() == 1; X = q['cells'][0].cuda().float(); names = [os.path.basename(p) for t in range(7) for p, b in some(d.task_images(t)[0], 4000, t) for _ in b]; which = [i for t in range(7) for p, b in some(d.task_images(t)[0], 4000, t) for i in range(len(b))]; assert len(names) == len(y)
def cones(f, ok=None):
    ok = np.ones(len(y), bool) if ok is None else ok; m = ConeMemory(); m.write(f[torch.from_numpy(~late & ok)].double().cpu(), y[~late & ok]); cl = np.array(sorted(m.means)); p = np.log(m.probabilities(f[torch.from_numpy(late & ok)].double().cpu(), list(cl))['fused'] + 1e-12); return p, 100 * (cl[p.argmax(1)] == y[late & ok]).mean(), cl
base, v, cl = cones(mean_max(X)); print(f'box average, fresh cones {v:.1f}', flush=True)
key = lambda n: n.split('__color_')[-1]; out = {}
def fit(target=None, w=0., steps=1500, seed=0):
    torch.manual_seed(seed); rows = torch.from_numpy((~late).nonzero()[0]).cuda(); Y = torch.from_numpy(y).cuda(); net, last, up = CellHead('attn').cuda(), nn.Linear(128, 28).cuda(), nn.Linear(128, 1024).cuda(); opt = torch.optim.AdamW([*net.parameters(), *last.parameters(), *up.parameters()], 2e-3, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    for _ in range(steps):
        k = rows[torch.randint(len(rows), (512,), device='cuda')]; x = X[k]; j = torch.randperm(512, device='cuda'); fl = torch.rand(512, device='cuda') < .5; x = torch.where(fl[:, None, None, None], x.flip(3), x); f = net(x); loss = F.cross_entropy(last(f), Y[k], label_smoothing=.1)
        if target is not None: loss = loss + w * (1 - F.cosine_similarity(up(f), target[k], dim=1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): return net(X)
two = [cones(fit(seed=s)) for s in (0, 1)]; print('head trained on all tasks at once', [round(v[1], 1) for v in two], 'with box average', [round(100 * (cl[(v[0] + base).argmax(1)] == y[late]).mean(), 1) for v in two], flush=True)
for file in ('giant3_heldout', 'dinov2l_heldout'):
    table = {key(k): v for k, v in torch.load(f'logs/teacher/{file}.pt', map_location='cpu').items()}; ok = np.array([key(n) in table and i < len(table[key(n)]) for n, i in zip(names, which)]); T = torch.stack([table[key(n)][i].float() if g else torch.zeros(1024) for n, i, g in zip(names, which, ok)])
    p, v, c = cones(T, ok); print(f'{file}: frames covered {100 * ok.mean():.0f} %, teacher cones {v:.1f}', flush=True)
    if ok.all():
        Z = T.cuda(); m = Z[torch.from_numpy(~late)]; Z = (Z - m.mean(0)) / m.std(0).clamp(min=1e-4)
        for w in (1., 5.): r = [cones(fit(Z, w, seed=s)) for s in (0, 1)]; print(f'   head taught by it, weight {w}:', [round(v[1], 1) for v in r], 'with box average', [round(100 * (cl[(v[0] + base).argmax(1)] == y[late]).mean(), 1) for v in r], flush=True)
