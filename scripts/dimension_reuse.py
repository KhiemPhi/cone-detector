"""Which channels can be reused without any map?   (CPU, logs/oracle_features/features.pt)

keep(j) = 1 - mean (new_j - old_j)^2 / var(old_j), on training boxes of the NEW task only, so a learner can compute it. 1: unchanged.
Old class memories are then read with the NEW detector on the channels with the highest keep. Accuracy: mean per class, labelled test boxes of
the old datasets, all classes seen so far as candidates. Control: the same number of random channels (5 draws).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from scipy.stats import spearmanr

torch.set_num_threads(8)
from yolo.crop_memory import CropMemory

D = torch.load('logs/oracle_features/features.pt', weights_only=False)
R, y, layers = {k: v.double() for k, v in D['rois'].items()}, D['label'].numpy(), D['layers']
SETS = ['hand', 'core50', 'gc6d']
origin, train = np.array([d for d, _ in D['origin']]), np.array([p for _, p in D['origin']]) == 'train'
T = lambda k: torch.from_numpy(k)
rng = np.random.default_rng(0)


def keep(a, b, k):
    a, b = a[T(k)], b[T(k)]
    return (1 - (b - a).pow(2).mean(0) / a.var(0).clamp(min=1e-12)).numpy()


def accuracy(stages, test, sets, boot=False):
    """stages: [(features, rows)] written one after the other; test features; -> {set: accuracy}, optionally with a 95 % interval"""
    m = CropMemory(test.shape[1], 1)
    for x, k in stages:
        m.write(x[T(k)], y[k])
    known, out = sorted(m.means), {}
    for d in sets:
        k = ~train & (origin == d) & np.isin(y, known)
        hit = np.array(known)[m.probabilities(test[T(k)], known)['mean'].argmax(1)] == y[k]
        mean = lambda q: 100 * np.mean([hit[q][y[k][q] == c].mean() for c in np.unique(y[k][q])])
        out[d] = round(float(mean(np.arange(len(hit)))), 1)
        if boot:
            v = [mean(rng.integers(0, len(hit), len(hit))) for _ in range(300)]
            out[d] = [out[d], *np.round(np.percentile(v, [2.5, 97.5]), 1).tolist()]
    return out


show = lambda r: '/'.join(str(v[0]) + f'[{v[1]}-{v[2]}]' if isinstance(v, list) else str(v) for v in r.values())
out = {}
for run in ('finetune', 'ours'):
    for t in (2, 3):
        old_sets, old, new = SETS[:t - 1], train & np.isin(origin, SETS[:t - 1]), train & (origin == SETS[t - 1])
        print(f'\n## {run} {t - 1}->{t}: stale memory of {"/".join(old_sets)} read with the new detector\nlayer  channels  kept>.8  agree*   all channels   top 10 %   top 25 %   top 50 %   random 25 %   rebuilt all')
        for i in layers:
            a, b = R[f'{run}{t - 1}', i], R[f'{run}{t}', i]
            s, true = keep(a, b, new), keep(a, b, old)
            go = lambda c: accuracy([(a[:, c], old), (b[:, c], new)], b[:, c], old_sets)
            n, rank = len(s), np.argsort(-s)
            r = out[f'{run} {t} {i}'] = dict(keep=s.round(3).tolist(), keep_on_old=true.round(3).tolist(), agree=round(float(spearmanr(s, true)[0]), 2), all=go(rank))
            for f in (.1, .25, .5):
                r[f'top{f}'] = go(rank[:max(2, round(f * n))])
            draws = [go(rng.choice(n, max(2, round(.25 * n)), replace=False)) for _ in range(5)]
            r['random'] = {d: round(float(np.mean([v[d] for v in draws])), 1) for d in old_sets}
            r['rebuilt'] = accuracy([(b, old), (b, new)], b, old_sets)
            print(f"{i:>2} {D['kinds'][i]:<6} {n:>4} {100 * (s > .8).mean():>7.0f}% {r['agree']:>6}   " + '   '.join(f'{show(r[k]):>10}' for k in ('all', 'top0.1', 'top0.25', 'top0.5', 'random', 'rebuilt')), flush=True)

# channels of all layers together, the real stream: hand written by detector 1, CORe50 by 2, GC6D by 3, all read with detector 3
hand, core, gc = (train & (origin == d) for d in SETS)
index = np.array([(i, j) for i in layers for j in range(R['ours1', i].shape[1])])
for run in ('finetune', 'ours'):
    raw = {t: torch.cat([R[f'{run}{t}', i] for i in layers], 1) for t in (1, 2, 3)}
    s = np.minimum(keep(raw[1], raw[2], core), keep(raw[2], raw[3], gc))
    mean, std = raw[1][T(hand)].mean(0), raw[1][T(hand)].std(0).clamp(min=1e-6)
    z = {t: ((v - mean) / std).clamp(-10, 10) for t, v in raw.items()}
    go = lambda c, boot=True: accuracy([(z[1][:, c], hand), (z[2][:, c], core), (z[3][:, c], gc)], z[3][:, c], SETS, boot)
    print(f'\n## {run}: all {len(s)} channels of all layers, whole stream, no map, read with detector 3 (hand/core50/gc6d)')
    for q in (.5, .7, .8, .9, .95):
        c = np.flatnonzero(s > q)
        if len(c) < 4:
            continue
        by = {int(i): int((index[c, 0] == i).sum()) for i in layers if (index[c, 0] == i).any()}
        r = out[f'{run} stream keep>{q}'] = dict(n=len(c), by_layer=by, accuracy=go(c), random=[go(rng.choice(len(s), len(c), replace=False), False) for _ in range(3)])
        print(f"keep > {q}: {len(c):>4} channels {show(r['accuracy'])}   random {show({d: round(float(np.mean([v[d] for v in r['random']])), 1) for d in SETS})}   per layer {by}", flush=True)
    r = out[f'{run} stream all'] = go(np.arange(len(s)))
    q = out[f'{run} stream rebuilt'] = accuracy([(z[3], hand), (z[3], core), (z[3], gc)], z[3], SETS, True)
    print('all channels', show(r), '\nrebuilt (not available)', show(q), flush=True)
for name, use in (('layer 4', [4]), ('layer 6', [6]), ('layer 8', [8]), ('layers 0-8', range(9)), ('layers 4-8', range(4, 9))):
    x = torch.cat([R['imagenet', i] for i in layers if i in use], 1)
    x = (x - x[T(hand)].mean(0)) / x[T(hand)].std(0).clamp(min=1e-6)
    r = out[f'frozen imagenet {name}'] = accuracy([(x, hand), (x, core), (x, gc)], x, SETS, True)
    print(f'frozen ImageNet {name}, {x.shape[1]} channels', show(r), flush=True)
x = torch.cat([R['oracle', i] for i in layers], 1)
x = (x - x[T(hand)].mean(0)) / x[T(hand)].std(0).clamp(min=1e-6)
print('oracle, all channels', show(accuracy([(x, hand), (x, core), (x, gc)], x, SETS, True)))
json.dump(out, open('logs/dimension_study/reuse.json', 'w'))
