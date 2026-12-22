"""How much of each task's classes is written in the parts of the tasks before it? CPU.  python scripts/parts_growth_test.py <run dir> <task> [parts]
Test-box features of the last detector. Parts (non-negative factorisation) from the boxes of the classes of tasks 1..t; reported: the share
of the features of the classes of task t+1 that a positive mix of them explains. Null: the same number of random positive directions."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
from sklearn.decomposition import NMF, non_negative_factorization
from yolo.data import DataManager
run, T, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 32
data = DataManager(json.load(open(run + '/results.json'))['settings'])
d = torch.load(f'{run}/diagnose_task{T}.pt', weights_only=False)
f, y = d['ftest'].numpy().astype(np.float64), d['ytest']
f = np.clip(f, 0, None) / (f.std(0) + 1e-6)
task = np.array([next(t for t in range(T) if c in data.tasks[t]) for c in y])


def explained(H, rows):
    W = non_negative_factorization(f[rows], H=H, n_components=len(H), update_H=False, init='custom', W=np.full((rows.sum(), len(H)), .1), max_iter=400)[0] if False else NMF(len(H), init='random', random_state=0, max_iter=400)._fit_transform(f[rows], H=H, update_H=False)[0]
    return 100 * (1 - ((f[rows] - W @ H) ** 2).sum() / ((f[rows] - f[rows].mean(0)) ** 2).sum())


rng = np.random.default_rng(0)
null = np.mean([explained(np.abs(rng.normal(size=(K, f.shape[1]))), task == t) for t in range(1, T)])
print(f'{K} parts. null (random positive directions): {null:.1f}%')
for t in range(1, T):
    k = min(K, int((task < t).sum()))
    H = NMF(k, init='nndsvda', max_iter=400, random_state=0).fit(f[task < t]).components_
    own = NMF(min(K, int((task == t).sum())), init='nndsvda', max_iter=400, random_state=0).fit(f[task == t])
    print(f'classes of task {t + 1}: {explained(H, task == t):.1f}% from the parts of tasks 1..{t};  {explained(own.components_, task == t):.1f}% from parts of their own', flush=True)
