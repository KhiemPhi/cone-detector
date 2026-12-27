"""The teacher's target of every labelled box of the held-out-stream protocol, from cached views (scripts/teacher_ceiling.py):
the views side by side, unit length, reduced to `dim` directions fitted on the training streams. {image name: (k, dim)}

    python scripts/teacher_table.py <model name as in the files> <view+view...> <out file> [dim=1024]
"""
import os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from yolo import distill
from yolo.crop_memory import CropMemory
from yolo.data import _folder

ROOT = 'data/yolo_protocols/instrument28_inc7_heldout'
model, views, out = sys.argv[1:4]
dim = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
items = {part: [x for x in _folder(ROOT, part) if x[1]] for part in ('train', 'test')}
f = [torch.load(f'logs/teacher/ceiling/{model}_{v}.pt') for v in views.split('+')]
x = {part: F.normalize(torch.cat([v[part] for v in f], 1), dim=1) for part in items}
mean = x['train'].mean(0)
torch.manual_seed(0)
_, _, V = torch.pca_lowrank(x['train'] - mean, q=dim, center=False, niter=4)
torch.save(dict(mean=mean, V=V, model=model, views=views), out.replace('.pt', '_basis.pt'))   # to put other pictures in the same space
x = {part: F.normalize((v - mean) @ V, dim=1) for part, v in x.items()}
y = {part: np.array([int(b[0]) for _, boxes in rows for b in boxes]) for part, rows in items.items()}
table = {}
for part, rows in items.items():
    at = 0
    for path, boxes in rows:
        table[os.path.basename(path)] = x[part][at:at + len(boxes)].float()
        at += len(boxes)
torch.save(table, out)
m = CropMemory(dim, 8)
m.write(x['train'], y['train'])
p = m.probabilities(x['test'], sorted(m.means))['fused']
names = [os.path.basename(path) for path, boxes in items['test'] for _ in boxes]
b = distill.along_streams(names, [np.array([[0, 0, 0, 1, 1, 1.]])] * len(names), p, None)
c = np.array(sorted(m.means))
print(f'{len(table)} frames, {dim} directions: the teacher names {100 * (c[p.argmax(1)] == y["test"]).mean():.1f} % of the held-out boxes, {100 * (c[b.argmax(1)] == y["test"]).mean():.1f} % with the belief of the stream')
