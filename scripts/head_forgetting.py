"""GC6D: after task T, how well are the true test boxes of each task's classes named, by the stored (moved) cones and by cones written afresh?
    CUDA_VISIBLE_DEVICES=1 python scripts/head_forgetting.py <run dir> <T> [test images] [train images per task]
Stored low, fresh high: moving the cones lost it. Both low: the features themselves no longer tell the old classes apart.
For a detector with a cone head also: fresh cones on the box averages of the backbone, and on both side by side."""
import sys, numpy as np, torch
sys.path.insert(0, '.')
from ultralytics import YOLO
import yolo.cone_head as ch
from yolo.cone_native import ConeMemory, box_features
from yolo.data import DataManager
run, T = sys.argv[1], int(sys.argv[2]); nt, nr = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (450, 400)
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); g = np.random.default_rng(0)
task = {c: t for t in range(T) for c in d.tasks[t]}
pick = lambda x, n: [x[i] for i in g.permutation(len(x))[:n]]
def split(items):
    items = [(p, [v for v in b if v[0] in task]) for p, b in items]; items = [x for x in items if x[1]]
    return [(p, np.array([v[1:] for v in b])) for p, b in items], np.array([v[0] for _, b in items for v in b])
te, tr = split(pick(d.test, nt)), split([x for t in range(T) for x in pick(d.task_images(t)[0], nr)])
net = YOLO(f'{run}/runs/task{T}/weights/last.pt').model.float().cuda().eval()
stored = ConeMemory(); stored.__dict__.update(torch.load(f'{run}/memory_task{T}.pt', weights_only=False))
F = {'as run': (box_features([net], tr[0], 640, 5)[0], box_features([net], te[0], 640, 5)[0])}
if ch.has_head(net):
    del net.model[-1].cone
    F['box average'] = (box_features([net], tr[0], 640, 5)[0], box_features([net], te[0], 640, 5)[0])
    F['both'] = tuple(torch.cat([a, b], 1) for a, b in zip(F['as run'], F['box average']))
of = np.array([task[c] for c in te[1]])
def grade(label, m, q):
    cl = np.array(sorted(set(m.means) & set(task))); ok = cl[m.probabilities(q, list(cl))['fused'].argmax(1)] == te[1]
    print(f'{label:28s} all {100*ok.mean():.1f} %   by task ' + '  '.join(f'{100*ok[of == t].mean():.0f}' for t in range(T)), flush=True)
print(f'{run.split("/")[-2]} after task {T}: {len(te[1])} test boxes'); grade('stored cones', stored, F['as run'][1])
for k, (a, b) in F.items():
    m = ConeMemory(); m.write(a, tr[1]); grade('fresh cones, ' + k, m, b)
