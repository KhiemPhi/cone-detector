""""None of these": boxes of objects the detector has not learnt yet are named as the nearest known class and count as false alarms.
Tests readouts that lower the score of a box that is far from every stored cone, with nothing but the cone memory:
    d2      squared distance of the box to the nearest class mean (or ray) in the metric of the readout
    e0      what d2 is expected to be for a box of the class itself, from the stored scatter: trace(P S)
    known   exp(-max(0, d2 - e0) / (2 T e0));  score = box score x class probability x known
Detections and features of every task are cached in the run directory (CPU). Grades mAP50 after every task.
python scripts/novelty_test.py <run dir> [first task] [last task]"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib.util, json
import numpy as np
import torch
torch.set_num_threads(6)
from ultralytics import YOLO
src = open('yolo/cone_native.py').read().replace('.cuda()', '').replace("device='cuda'", "device='cpu'")
spec = importlib.util.spec_from_loader('cone_native_cpu', loader=None)
cn = importlib.util.module_from_spec(spec)
exec(compile(src, 'cone_native_cpu', 'exec'), cn.__dict__)
from yolo.data import DataManager
from yolo.detector import predict
from yolo.evaluation import box_iou, score

run = sys.argv[1]
args = json.load(open(run + '/results.json'))['settings']
data = DataManager(args)
last = max(t for t in range(data.nb_tasks) if os.path.exists(f'{run}/memory_task{t + 1}.pt'))
a, b = (int(sys.argv[2]) - 1 if len(sys.argv) > 2 else 0), (int(sys.argv[3]) - 1 if len(sys.argv) > 3 else last)
T = [.25, .5, 1., 2., 4., 8.]
names = ['run'] + [f'{k} T={t:g}' for k in ('mean', 'rays', 'both', 'held') for t in T]
table, auc, ratio = [], [], {}
for t in range(a, min(b, last) + 1):
    file = f'{run}/novelty_task{t + 1}.pt'
    if not os.path.exists(file):
        weights = f'{run}/runs/task{t + 1}/weights/last.pt'
        model = YOLO(weights)
        found = []
        for k in range(0, len(data.test), 32):
            for r in model.predict([p for p, _ in data.test[k:k + 32]], conf=.001, imgsz=args['image_size'], verbose=False, max_det=100, device='cpu'):
                found.append(torch.cat([r.boxes.cls[:, None], r.boxes.xyxyn, r.boxes.conf[:, None]], 1).numpy().reshape(-1, 6))
        f = cn.box_features([YOLO(weights).model.float().eval()], [(p, q[:, 1:5]) for (p, _), q in zip(data.test, found)], args['image_size'])[0]
        torch.save(dict(found=found, f=f), file)
    c = torch.load(file, weights_only=False)
    found, f, seen = c['found'], c['f'], data.seen(t)
    m = cn.ConeMemory()
    m.__dict__.update(torch.load(f'{run}/memory_task{t + 1}.pt', weights_only=False))
    s = m.spread()
    S = m.scatter / sum(m.counts.values()) / s[:, None] / s
    P = torch.linalg.inv(.7 * S + .3 * torch.eye(len(S), dtype=S.dtype))
    e0 = float((P * S).sum())
    q = f.double() / s
    qq = ((q @ P) * q).sum(1)
    d = lambda v: q @ (v @ P).T - .5 * ((v @ P) * v).sum(1)
    means = torch.stack([m.means[k] for k in seen]) / s
    d_mean = (qq[:, None] - 2 * d(means)).min(1).values.numpy()
    d_rays = torch.stack([(qq[:, None] - 2 * d(torch.from_numpy(m.rays[k]) / s)).min(1).values for k in seen], 1).min(1).values.numpy()
    p = m.probabilities(f, seen)['fused']
    # 'held': the reference of a class is the median d2 of its held-out boxes (frames of the training recordings that were not trained
    # on) when the class was written, as a multiple of e0: one number per class is kept
    hfile = f'{run}/novelty_held_task{t + 1}.pt'
    if not os.path.exists(hfile):
        items = [(pth, [v for v in bx if v[0] in data.tasks[t] or v[0] in seen]) for pth, bx in data.task_images(t)[1]]
        items = [x for x in items if x[1]]
        hf = cn.box_features([YOLO(f'{run}/runs/task{t + 1}/weights/last.pt').model.float().eval()], [(pth, np.array([v[1:] for v in bx])) for pth, bx in items], args['image_size'])[0]
        torch.save(dict(f=hf, y=np.array([v[0] for _, bx in items for v in bx])), hfile)
    h = torch.load(hfile, weights_only=False)
    hq = h['f'].double() / s
    for k in np.unique(h['y']).tolist():
        if k in data.tasks[t] or k not in ratio:
            z = hq[torch.from_numpy(h['y'] == k)] - m.means[k] / s
            ratio[k] = float(((z @ P) * z).sum(1).median()) / e0
    dm = qq[:, None] - 2 * d(means)
    near = dm.argmin(1).numpy()
    ref_held = e0 * np.array([ratio.get(k, float(np.median(list(ratio.values())))) for k in seen])[near]

    def grade(known):
        out, j = [], 0
        for g in found:
            rows = []
            for r in g:
                rows += [[seen[k], *r[1:5], r[5] * p[j, k] * known[j]] for k in np.argsort(-p[j])[:3]]
                j += 1
            out.append(np.array(rows).reshape(-1, 6))
        return score(out, data.ground_truth, data.tasks[:t + 1])['mAP50']
    row = [grade(np.ones(len(p)))]
    for dist, ref in ((d_mean, e0), (d_rays, e0), (None, e0), (d_mean, ref_held)):
        for temp in T:
            k = lambda x: np.exp(-np.maximum(0, x - ref) / (2 * temp * ref))
            row.append(grade(k(d_mean) * k(d_rays) if dist is None else k(dist)))
    table.append(row)
    # can the distance tell boxes on known objects from boxes on objects not learnt yet? (boxes with score > .25 that sit on a label)
    lab, j = [], 0
    for g, truth in zip(found, data.ground_truth):
        for r in g:
            if r[5] > .25 and len(truth):
                iou = box_iou(r[None, 1:5], truth[:, 1:])[0]
                if iou.max() >= .5:
                    lab.append((j, truth[iou.argmax(), 0] in seen))
            j += 1
    idx, y = np.array([i for i, _ in lab]), np.array([k for _, k in lab])
    def roc(x):
        if y.all() or not y.any():
            return float('nan')
        r = np.argsort(np.argsort(-x[idx]))
        return (r[y].sum() - y.sum() * (y.sum() - 1) / 2) / (y.sum() * (~y).sum())
    auc.append([roc(d_mean), roc(d_rays), float(np.median(d_mean[idx][y]) / e0), float(np.median(d_mean[idx][~y]) / e0) if (~y).any() else float('nan')])
    print(f'task {t + 1}: held-out d2/e0 of the classes {np.round(sorted(ratio.values()), 1).tolist()[:3]}..{np.round(max(ratio.values()), 1)}; run {row[0]:.1f}; best {names[int(np.argmax(row))]} {max(row):.1f}; known from unknown by distance: AUC mean {auc[-1][0]:.2f}, rays {auc[-1][1]:.2f}; '
          f'd2/e0 median: known {auc[-1][2]:.1f}, unknown {auc[-1][3]:.1f}', flush=True)
table = np.array(table)
print('\naverage over the tasks:')
for n, v in sorted(zip(names, table.mean(0)), key=lambda x: -x[1]):
    print(f'  {n:14s} {v:.2f}   by task {np.round(table[:, names.index(n)], 1).tolist()}')
