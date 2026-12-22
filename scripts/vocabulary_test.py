"""Is the vocabulary of the first task enough for later classes? CPU. Compares the box features of the cone-native detector (after task 7)
with the crop features of the pretrained ViT. k directions are taken from the boxes of the classes of task 1 only (principal directions),
all boxes are written in them. Reported: share of the spread between the class means that survives (task 1 / later classes), and naming
accuracy among all classes in those directions (half of the boxes write the classes, half are named), task 1 / later classes."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
torch.set_num_threads(8)
from yolo import cone_native as cn


def study(name, f, y, first):
    f = f.double()
    f = (f - f.mean(0)) / f.std(0).clamp(min=1e-6)
    classes = sorted(set(y.tolist()))
    one = np.isin(y, first)
    half = np.arange(len(y)) % 2 == 0
    V = torch.linalg.svd(f[torch.from_numpy(one)] - f[torch.from_numpy(one)].mean(0), full_matrices=False)[2]
    means = torch.stack([f[torch.from_numpy(y == c)].mean(0) for c in classes])
    g = np.isin(classes, first)

    def name_(z):
        m = cn.ConeMemory(); m.write(z[torch.from_numpy(half)], y[half])
        p = np.array(classes)[m.probabilities(z[torch.from_numpy(~half)], classes)['fused'].argmax(1)]
        yt = y[~half]
        return [round(100 * float(np.mean([(p == yt)[yt == c].mean() for c in cl if (yt == c).any()])), 1) for cl in (first, [c for c in classes if c not in first])]
    print(f'{name}: {len(y)} boxes, {len(classes)} classes, {f.shape[1]} numbers; all directions: naming {name_(f)}')
    for k in (16, 32, 64, 128):
        P = V[:k].T
        kept = lambda rows: round(100 * float(((means[rows] - means.mean(0)) @ P).pow(2).sum() / (means[rows] - means.mean(0)).pow(2).sum()), 1)
        print(f'   {k:4d} directions of task 1: spread between classes kept {kept(g)} / {kept(~g)}; naming {name_(f @ P)}', flush=True)


run = 'logs/yolo26n/core50/inc10/cone_native_v2/seed0'
import json
from yolo.data import DataManager
data = DataManager(json.load(open(run + '/results.json'))['settings'])
d = torch.load(f'{run}/diagnose_task7.pt', weights_only=False)
study('cone-native detector (518 test boxes)', d['ftest'], d['ytest'], data.tasks[0])
v = torch.load('logs/novelty/cache/core50.pt', weights_only=False)
y = v['test_y'][:, 0].numpy()
seen = [c for t in v['tasks'][:7] for c in t]
k = np.isin(y, seen)
rng = np.random.default_rng(0)
sub = np.where(k)[0][np.sort(rng.choice(k.sum(), 518, replace=False))]
study('pretrained ViT, same number of boxes', v['test_x'][sub], y[sub], list(v['tasks'][0]))
study('pretrained ViT, all test boxes of 7 tasks', v['test_x'][torch.from_numpy(k)], y[k], list(v['tasks'][0]))
