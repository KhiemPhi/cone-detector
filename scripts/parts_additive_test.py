"""Are later classes positive mixes of parts learned from the first classes? CPU.  python scripts/parts_additive_test.py <run dir> <task>
Test-box features of the last detector (one network, so no drift). Parts: non-negative factorisation of the boxes of the classes of task 1
only, or of all classes. Every box is then written as a positive mix of the parts. Reported: how much of the features the mix explains,
for classes of task 1 and of later tasks, and naming accuracy from the mixes (half of the boxes write the classes, half are named)."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
from sklearn.decomposition import NMF
from yolo import cone_native as cn
from yolo.data import DataManager
run, T = sys.argv[1], int(sys.argv[2])
data = DataManager(json.load(open(run + '/results.json'))['settings'])
d = torch.load(f'{run}/diagnose_task{T}.pt', weights_only=False)
f, y, seen = d['ftest'].numpy().astype(np.float64), d['ytest'], data.seen(T - 1)
f = np.clip(f, 0, None) / (f.std(0) + 1e-6)               # activations are almost all positive already
print('share of the feature energy below zero: %.4f' % (np.clip(d['ftest'].numpy(), None, 0) ** 2).sum() / (d['ftest'].numpy() ** 2).sum() if False else '', end='')
first = np.isin(y, data.tasks[0])
half = np.arange(len(y)) % 2 == 0


def name(z):
    m = cn.ConeMemory(); m.write(torch.from_numpy(z[half]), y[half])
    p = np.array(seen)[m.probabilities(torch.from_numpy(z[~half]), seen)['mean'].argmax(1)]
    yt = y[~half]
    return [round(100 * float(np.mean([(p == yt)[yt == c].mean() for c in g if (yt == c).any()])), 1) for g in (data.tasks[0], [c for c in seen if c not in data.tasks[0]])]


explained = lambda z, H, k: round(100 * (1 - ((f[k] - z[k] @ H) ** 2).sum() / ((f[k] - f[k].mean(0)) ** 2).sum()), 1)
print('boxes:', len(y), 'of them task 1:', int(first.sum()))
print('raw features: naming, classes of task 1 / later classes', name(f))
for k in (16, 32, 64, 128):
    for tag, rows in (('task 1 only', first), ('all classes', np.ones(len(y), bool))):
        nmf = NMF(k, init='nndsvda', max_iter=400, random_state=0).fit(f[rows])
        z = nmf.transform(f)
        print(f'{k:4d} parts from {tag}: explained, task 1 / later {explained(z, nmf.components_, first)} / {explained(z, nmf.components_, ~first)};  naming, task 1 / later {name(z)}', flush=True)
