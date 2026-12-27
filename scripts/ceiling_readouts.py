"""Readouts on cached teacher features of the held-out-stream protocol (scripts/teacher_ceiling.py):
    python scripts/ceiling_readouts.py <model name as in the file> <view>[+<view>...] ...
cones, nearest neighbours, logistic regression; per box, with the belief of the stream, and per whole stream."""
import os, re, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from sklearn.linear_model import LogisticRegression
from yolo import distill
from yolo.crop_memory import CropMemory
from yolo.data import _folder

ROOT = 'data/yolo_protocols/instrument28_inc7_heldout'
items = {part: [x for x in _folder(ROOT, part) if x[1]] for part in ('train', 'test')}
y = {part: np.array([int(b[0]) for _, boxes in rows for b in boxes]) for part, rows in items.items()}
names = [os.path.basename(path) for path, boxes in items['test'] for _ in boxes]
stream = np.array([distill.stream_key(n)[0] for n in names])
one = [np.array([[0, 0, 0, 1, 1, 1.]])] * len(names)


def line(label, p, classes):
    classes = np.array(classes)
    right = classes[p.argmax(1)] == y['test']
    belief = classes[distill.along_streams(names, one, p, None).argmax(1)] == y['test']
    whole = [classes[np.log(p[stream == s] + 1e-9).sum(0).argmax()] == y['test'][stream == s][0] for s in np.unique(stream)]
    print(f'  {label:28s} per box {100 * right.mean():5.1f}   with belief {100 * belief.mean():5.1f}   whole stream {100 * np.mean(whole):5.1f} ({int(np.sum(whole))} of {len(whole)})', flush=True)


model = sys.argv[1]
for combo in sys.argv[2:]:
    f = [torch.load(f'logs/teacher/ceiling/{model}_{v}.pt') for v in combo.split('+')]
    x, q = (F.normalize(torch.cat([v[part] for v in f], 1), dim=1) for part in ('train', 'test'))
    print(model, combo, flush=True)
    m = CropMemory(x.shape[1], 8)
    m.write(x, y['train'])
    line('cones', m.probabilities(q, sorted(m.means))['fused'], sorted(m.means))
    sim = (q @ x.T).float()
    top = sim.topk(10, 1)
    votes = torch.zeros(len(q), 28).scatter_add_(1, torch.from_numpy(y['train'])[top.indices], torch.exp(top.values / .05))
    line('10 nearest neighbours', (votes / votes.sum(1, keepdim=True)).numpy(), list(range(28)))
    for C in (1., 10.):
        clf = LogisticRegression(C=C, max_iter=300).fit(x.numpy(), y['train'])
        line(f'logistic regression C={C:g}', clf.predict_proba(q.numpy()), list(clf.classes_))
