"""Transport fitted with a strength chosen per task, not fixed: among ridge maps and gain-and-offset maps with a shrunk correction, the
one with the smallest error on boxes left out of the fit (5 blocks of consecutive frames, each left out once) is taken, then fitted on
all boxes. No test data is used. Replays the stream from the cache of scripts/transport_study.py and names the labelled test boxes.
python scripts/transport_cv_test.py <run dir> <task>"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
torch.set_num_threads(8)
from yolo import cone_native as cn
from yolo.data import DataManager
run, T = sys.argv[1], int(sys.argv[2])
data = DataManager(json.load(open(run + '/results.json'))['settings'])
d = torch.load(f'{run}/transport_study_task{T}.pt', weights_only=False)
cache, seen = d['cache'], data.seen(T - 1)
k = np.isin(d['ytest'], seen)
ftest, ytest = d['ftest'][k], d['ytest'][k]


def ridge(u, v, lam, base=None):
    if base is not None:
        v = v - (u @ base[0] + base[1])
    mu, mv = u.mean(0), v.mean(0)
    s = u.std(0).clamp(min=1e-6)
    a = (u - mu) / s
    A = torch.linalg.solve(a.T @ a / len(a) + lam * torch.eye(u.shape[1], dtype=u.dtype), a.T @ (v - mv) / len(a)) / s[:, None]
    b = mv - mu @ A
    return (A, b) if base is None else (base[0] + A, base[1] + b)


def gains(u, v):
    mu, mv = u.mean(0), v.mean(0)
    g = (((u - mu) * (v - mv)).mean(0) / ((u - mu) ** 2).mean(0).clamp(min=1e-9)).clamp(.25, 4.)
    return torch.diag(g), mv - mu * g

WAYS = {f'ridge {l:g}': (lambda u, v, l=l: ridge(u, v, l)) for l in (.001, .01, .1, 1.)}
WAYS.update({f'gain + correction {l:g}': (lambda u, v, l=l: ridge(u, v, l, gains(u, v))) for l in (.1, 1., 10., 100.)})
WAYS['gain and offset'] = gains


def choose(u, v, ways, folds=5):
    fold, scale, err = np.arange(len(u)) * folds // len(u), v.var(0).clamp(min=1e-12), {}
    for name in ways:
        e = 0.
        for f in range(folds):
            tr, te = torch.from_numpy(fold != f), torch.from_numpy(fold == f)
            A, b = WAYS[name](u[tr], v[tr])
            e += float((((u[te] @ A + b - v[te]) ** 2).mean(0) / scale).mean()) / folds
        err[name] = e
    return min(err, key=err.get), err


def grade(m):
    out = []
    for t in range(T):
        cl = [c for c in data.tasks[t] if c in seen]
        kk = np.isin(ytest, cl)
        if kk.any():
            p = np.array(seen)[m.probabilities(ftest[kk], seen)['fused'].argmax(1)]
            out.append(round(100 * float(np.mean([(p == ytest[kk])[ytest[kk] == c].mean() for c in cl if (ytest == c).any()])), 1))
    return f'{out}  all {np.mean(out):.1f}  old tasks {np.mean(out[:-1]):.1f}'

for label, ways in (('chosen per task among all', list(WAYS)), ('chosen per task among ridge maps', [w for w in WAYS if w.startswith('ridge')]),
                    ('chosen per task among gain + correction', [w for w in WAYS if w.startswith('gain')])) + tuple((w, [w]) for w in WAYS):
    m, picked = cn.ConeMemory(), []
    for c in cache:
        y = c['labels']
        if c['old'] is not None:
            u, v = c['old'].double(), c['new'].double()
            name, err = choose(u, v, ways) if len(ways) > 1 else (ways[0], {})
            picked.append(name)
            if label == 'chosen per task among all':
                print('   left-out error:', {k: round(e, 3) for k, e in err.items()}, flush=True)
            m.move(*WAYS[name](u, v))
        m.write(c['new'][torch.from_numpy(y >= 0)], y[y >= 0])
    print(f'{label:42s}', grade(m), '' if len(ways) == 1 else f'| picked {picked}', flush=True)
