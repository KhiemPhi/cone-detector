"""What did a task do to every channel?   python scripts/dimension_functions.py [--selftest]      (CPU)

function   for each channel the simplest of nested explanations of new_j that reaches R2 >= .8 on unseen test images:
             same      new_j = old_j
             rescaled  new_j = a old_j + b
             bent      new_j = f(old_j), f piecewise linear with 8 knots
             swapped   new_j = a old_k + b, the best other channel k
             few       linear in at most 5 old channels (orthogonal matching pursuit)
             mixed     linear in all old channels of the layer
             curved    sum of piecewise linear functions of all old channels
             rewritten none of them
           Fitted on training images. R2 over the test points of all datasets seen so far. `new only`: fitted on images of the new task, scored
           on the old datasets (what a learner can do). `back`: old_j from all new channels (curved): is the old information still there?
origin     size of the change made by the layer itself / inherited from the layers before it; share of the own part due to batch norm alone
content    of every old channel: share of variance explained by class, dataset, and each visual property of the box
"""
import json
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

torch.set_num_threads(10)
SELF = '--selftest' in sys.argv
SETS, LIMIT = ['hand', 'core50', 'gc6d'], .8
KINDS = ['same', 'rescaled', 'bent', 'swapped', 'few', 'mixed', 'curved']


def r2(p, y):
    """per channel, over all rows"""
    return (1 - (p - y).pow(2).sum(0) / (y - y.mean(0)).pow(2).sum(0).clamp(min=1e-9)).numpy()


def ridge(x, y, e=1e-3):
    mx, my = x.mean(0), y.mean(0)
    a, b = x - mx, y - my
    g = a.T @ a
    A = torch.linalg.solve(g + e * g.diagonal().mean() * torch.eye(len(g), dtype=g.dtype), a.T @ b)
    return lambda q: (q - mx) @ A + my


def hinges(x, n):
    """x -> [x, max(0, x - knot)], knots at quantiles of the training points; columns standardised"""
    q = torch.quantile(x, torch.linspace(0, 1, n + 2, dtype=x.dtype)[1:-1], dim=0)
    f = lambda v: torch.cat([v] + [(v - k).clamp(min=0) for k in q], 1)
    z = f(x)
    m, s = z.mean(0), z.std(0).clamp(min=1e-6)
    return lambda v: (f(v) - m) / s


def own(x, y, q, n):
    """every channel from itself: linear (n = 0) or piecewise linear"""
    k = torch.quantile(x, torch.linspace(0, 1, n + 2, dtype=x.dtype)[1:-1], dim=0) if n else x[:0]
    f = lambda v: torch.stack([torch.ones_like(v), v] + [(v - z).clamp(min=0) for z in k], 2).transpose(0, 1)    # channel, row, basis
    a = f(x)
    g = a.transpose(1, 2) @ a
    e = 1e-6 * g.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(g.shape[1], dtype=g.dtype)
    w = torch.linalg.solve(g + e, a.transpose(1, 2) @ y.T[:, :, None])
    return (f(q) @ w)[:, :, 0].T


def pursuit(x, y, q, n, other):
    """every channel of y from at most n channels of x; other: the channel itself is excluded"""
    mx, sx, my = x.mean(0), x.std(0).clamp(min=1e-6), y.mean(0)
    a, b, c = (x - mx) / sx, y - my, (q - mx) / sx
    G, H, out = a.T @ a, a.T @ b, []
    for j in range(y.shape[1]):
        pick, left = [], H[:, j].clone()
        for _ in range(n):
            s = left.abs()
            if other:
                s[j] = -1
            s[pick] = -1
            pick.append(int(s.argmax()))
            w = torch.linalg.solve(G[pick][:, pick] + 1e-6 * len(a) * torch.eye(len(pick), dtype=G.dtype), H[pick, j])
            left = H[:, j] - G[:, pick] @ w
        out.append(c[:, pick] @ w + my[j])
    return torch.stack(out, 1)


def explain(x, y, q, kinds=KINDS):
    """predictions for q of every explanation fitted on x -> y"""
    out = {}
    for k in kinds:
        out[k] = (q if k == 'same' else own(x, y, q, 0) if k == 'rescaled' else own(x, y, q, 8) if k == 'bent' else pursuit(x, y, q, 1, True) if k == 'swapped'
                  else pursuit(x, y, q, 5, False) if k == 'few' else ridge(x, y)(q) if k == 'mixed' else (lambda h: ridge(h(x), y, 1e-2)(h(q)))(hinges(x, 3)))
    return out


def names(score):
    best, done = np.array(['rewritten'] * len(score['same']), dtype=object), np.zeros(len(score['same']), bool)
    for k in KINDS:
        hit = ~done & (score[k] >= LIMIT)
        best[hit], done = k, done | hit
    return best


if SELF:
    torch.manual_seed(0)
    n, C = 6000, 64
    x = torch.randn(n, C, dtype=torch.double) @ (torch.eye(C, dtype=torch.double) + .05 * torch.randn(C, C, dtype=torch.double))
    y, noise = x.clone(), lambda: .1 * torch.randn(n, dtype=torch.double)
    truth = np.repeat(['same', 'rescaled', 'bent', 'swapped', 'few', 'mixed', 'curved', 'rewritten'], 8)
    for j in range(C):
        k = (j + 29) % C
        y[:, j] = {'same': x[:, j], 'rescaled': -2 * x[:, j] + 1, 'bent': (x[:, j]).abs() * 2, 'swapped': 3 * x[:, k] - 1, 'few': x[:, k] - x[:, (k + 3) % C] + x[:, (k + 7) % C],
                   'mixed': x @ torch.randn(C, dtype=torch.double) / 8, 'curved': (x.abs() @ torch.randn(C, dtype=torch.double)) / 3, 'rewritten': 10 * torch.randn(n, dtype=torch.double)}[truth[j]] + noise()
    got = names({k: r2(v, y[4000:]) for k, v in explain(x[:4000], y[:4000], x[4000:]).items()})
    for k in dict.fromkeys(truth):
        print(k, '->', dict(zip(*np.unique(got[truth == k].astype(str), return_counts=True))))
    assert (got == truth).mean() > .95
    sys.exit('selftest passed')

P = torch.load('logs/dimension_study/points.pt', weights_only=False)
F = torch.load('logs/oracle_features/features.pt', weights_only=False)
X, layers, kinds = P['points'], P['layers'], F['kinds']
origin, train = np.array([w[0] for w in P['where']]), np.array([w[1] for w in P['where']]) == 'train'
image = np.array([w[2] for w in P['where']])
T = torch.from_numpy
box_y, box_origin = F['label'].numpy(), np.array([d for d, _ in F['origin']])
box_train, props = np.array([p for _, p in F['origin']]) == 'train', P['props'].double()
assert len(props) == len(box_y)


def content(a, sets):
    """share of variance of every channel explained by class (within a dataset), dataset, and each property (within a dataset)"""
    k = box_train & np.isin(box_origin, sets)
    a, y, o, p = a[T(k)].double(), box_y[k], box_origin[k], props[T(k)]
    cls, pro = [], []
    for d in sets:
        q = T(o == d)
        z, v = a[q] - a[q].mean(0), p[q]
        lab, total = y[o == d], (a[q] - a[q].mean(0)).pow(2).sum(0).clamp(min=1e-9)
        groups = np.unique(lab)
        between = sum((lab == c).sum() * z[T(lab == c)].mean(0).pow(2) for c in groups)
        raw = (between / total).numpy()
        cls.append((raw - (len(groups) - 1) / len(lab)) / (1 - (len(groups) - 1) / len(lab)))        # chance removed
        ranks = v.argsort(0).argsort(0).double()
        zr = z.argsort(0).argsort(0).double()
        u, w = (ranks - ranks.mean(0)) / ranks.std(0), (zr - zr.mean(0)) / zr.std(0)
        pro.append(((w.T @ u / len(u)) ** 2).numpy())
    total = (a - a.mean(0)).pow(2).sum(0).clamp(min=1e-9)
    data = sum((o == d).sum() * (a[T(o == d)].mean(0) - a.mean(0)).pow(2) for d in sets) / total
    return np.mean(cls, 0), data.numpy(), np.mean(pro, 0)


out, table = {}, {}
for run in ('finetune', 'ours'):
    for t in (2, 3):
        seen, olds, new = SETS[:t], SETS[:t - 1], SETS[t - 1]
        fit, fit_new = T(train & np.isin(origin, seen)), T(train & (origin == new))
        test, test_old = T(~train & np.isin(origin, seen)), T(~train & np.isin(origin, olds))
        half = T(image[(~train & np.isin(origin, seen))] % 2 == 0)
        print(f'\n## {run} {t - 1}->{t}  share of channels (%) by simplest function | median R2 of same, rescaled, bent, mixed, curved | fitted on new task only, scored on old data: rescaled, mixed'
              ' | old recoverable from new: median R2 | change: own part %, of which batch norm % | class signal in old channels that stay / that do not', flush=True)
        for i in layers:
            o, n, l, b = (X[k].double() for k in ((f'{run}{t - 1}', i), (f'{run}{t}', i), ('local', run, t, i), ('norm', run, t, i)))
            p = explain(o[fit], n[fit], o[test])
            s = {k: r2(v, n[test]) for k, v in p.items()}
            kind = names(s)
            split = float(spearmanr(r2(p['curved'][half], n[test][half]), r2(p['curved'][~half], n[test][~half]))[0])
            legal = {k: r2(v, n[test_old]) for k, v in explain(o[fit_new], n[fit_new], o[test_old], ['rescaled', 'mixed']).items()}
            back = r2(explain(n[fit], o[fit], n[test], ['curved'])['curved'], o[test])
            e = lambda u, v: (u[test] - v[test]).pow(2).mean(0).numpy()
            local, inherited, total = e(l, o), e(n, l), e(n, o)
            share, bn = local / (local + inherited + 1e-12), 1 - e(l, b) / np.maximum(local, 1e-12)
            cls, dom, pro = content(F['rois'][f'{run}{t - 1}', i], olds)
            out[f'{run} {t} {i}'] = dict(kind=kind.tolist(), r2={k: v.round(3).tolist() for k, v in s.items()}, legal={k: v.round(3).tolist() for k, v in legal.items()}, back=back.round(3).tolist(), own=share.round(3).tolist(),
                                         batchnorm=bn.round(3).tolist(), cls=cls.round(3).tolist(), dataset=dom.round(3).tolist(), props=pro.round(3).tolist(), split_half=round(split, 3))
            c = {k: round(100 * float((kind == k).mean())) for k in KINDS + ['rewritten']}
            med = lambda v: f'{np.median(v):.2f}'
            stay = s['rescaled'] >= .5
            print(f"{i:>2} {kinds[i]:<6}{len(kind):>4} | " + ' '.join(f'{k} {v}' for k, v in c.items() if v) + ' | ' + ' '.join(med(s[k]) for k in ('same', 'rescaled', 'bent', 'mixed', 'curved'))
                  + f" | {med(legal['rescaled'])} {med(legal['mixed'])} | {med(back)} | {100 * np.median(share):.0f} {100 * np.median(bn):.0f} | "
                  + (f'{cls[stay].mean():.2f}' if stay.any() else '-') + ' / ' + (f'{cls[~stay].mean():.2f}' if (~stay).any() else '-') + f' | halves agree {split:.2f}', flush=True)
json.dump(dict(channels=out, props=P['prop_names']), open('logs/dimension_study/functions.json', 'w'))

print('\n## what is kept, by content (channels of all layers; each channel counted under its strongest content, weak < .1 apart). kept: R2 >= .5 after rescaling')
groups = {'colour/brightness': [0, 1, 2, 3], 'texture/edges': [4, 5, 6], 'size/shape': [7, 8], 'position': [9, 10]}
for run in ('finetune', 'ours'):
    for t in (2, 3):
        for part, use in (('layers 0-4', range(5)), ('layers 5-8', range(5, 9)), ('layers 9-22', range(9, 23))):
            rows = []
            for i in layers:
                if i in use:
                    r = out[f'{run} {t} {i}']
                    pr = np.array(r['props'])
                    v = np.stack([r['cls']] + [pr[:, g].max(1) for g in groups.values()], 1)
                    top = np.where(v.max(1) < .1, 'weak', np.array(['class'] + list(groups), dtype=object)[v.argmax(1)])
                    rows += list(zip(top, np.array(r['r2']['rescaled']), r['back']))
            top, keep, back = np.array([q[0] for q in rows]), np.array([q[1] for q in rows]), np.array([q[2] for q in rows])
            print(f'{run} {t - 1}->{t} {part:<12}' + '  '.join(f'{k}: {(top == k).sum()} ch, kept {100 * (keep[top == k] >= .5).mean():.0f}%, recoverable {100 * (back[top == k] >= .5).mean():.0f}%' for k in ['class', *groups, 'weak'] if (top == k).any()))
