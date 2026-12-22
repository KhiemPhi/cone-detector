"""Where a cone-native run loses, after its last finished task:
  boxes     are the objects found at all (one class "object": AP50 and the share of labelled objects with a box of IoU >= .5)
  naming    labelled boxes given: named right among all classes seen / among the classes of their own task (the difference is
            confusion between tasks); the same on the held-out frames of the training recordings (the difference is new scenes)
  by task   named right, by the task that brought the class (old tasks low = forgetting)
  pairs     the most frequent wrong names
python scripts/failure_breakdown.py <device> <run dir> [<run dir> ...]"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import collections, json
import numpy as np
import torch
from ultralytics import YOLO
from yolo import cone_native as cn
from yolo.data import DataManager
from yolo.detector import predict
from yolo.evaluation import box_iou, score

for run in sys.argv[2:]:
    res = json.load(open(run + '/results.json'))
    args, data = res['settings'], None
    data = DataManager(args)
    T = max(t for t in range(data.nb_tasks) if os.path.exists(f'{run}/memory_task{t + 1}.pt'))
    weights, seen = f'{run}/runs/task{T + 1}/weights/last.pt', data.seen(T)
    memory = cn.ConeMemory()
    memory.__dict__.update(torch.load(f'{run}/memory_task{T + 1}.pt', weights_only=False))
    net, origin = YOLO(weights).model.float().cuda().eval(), {c: t for t in range(T + 1) for c in data.tasks[t]}
    print(f'\n=== {run}: after task {T + 1} of {data.nb_tasks}, {len(seen)} classes; test mAP50 by task so far: {[s["fused"]["mAP50"] for s in res["steps"]]}')

    found = predict(YOLO(weights), data.test, args)
    truth = [g[np.isin(g[:, 0], seen)] for g in data.ground_truth]
    hit = [box_iou(g[:, 1:], p[p[:, 5] > .25][:, 1:5]).max(1) >= .5 if len(p[p[:, 5] > .25]) else np.zeros(len(g), bool) for g, p in zip(truth, found) if len(g)]
    objects = [np.c_[np.zeros(len(g)), g[:, 1:]] for g in truth]
    print(f'boxes:  AP50 as one class {score(found, objects, [[0]])["mAP50"]};  labelled objects with a box (score > .25, IoU >= .5): {100 * np.concatenate(hit).mean():.1f} %;  boxes per image (score > .25): {np.mean([(p[:, 5] > .25).sum() for p in found]):.2f}, labelled {np.mean([len(g) for g in truth]):.2f}')

    def naming(items, label):
        items = [(p, [b for b in boxes if b[0] in seen]) for p, boxes in items]
        items = [x for x in items if x[1]]
        y = np.array([b[0] for _, boxes in items for b in boxes])
        f = cn.box_features([net], [(p, np.array([b[1:] for b in boxes])) for p, boxes in items], args['image_size'])[0]
        pr = memory.probabilities(f, seen)['fused']
        pred = np.array(seen)[pr.argmax(1)]
        per = lambda ok: 100 * float(np.mean([ok[y == c].mean() for c in seen if (y == c).any()]))
        own = np.zeros(len(y), bool)
        for t in range(T + 1):
            k, cols = np.isin(y, data.tasks[t]), [seen.index(c) for c in data.tasks[t]]
            if k.any():
                own[k] = np.array(data.tasks[t])[pr[k][:, cols].argmax(1)] == y[k]
        by = [round(100 * float(np.mean([(pred == y)[y == c].mean() for c in data.tasks[t] if (y == c).any()])), 1) for t in range(T + 1) if np.isin(y, data.tasks[t]).any()]
        cross = 100 * float(np.mean([origin[a] != origin[b] for a, b in zip(y[pred != y], pred[pred != y])])) if (pred != y).any() else 0.
        print(f'naming, {label} ({len(y)} boxes): right among all {len(seen)} classes {per(pred == y):.1f} %;  among the classes of their own task {per(own):.1f} %;  of the wrong names, {cross:.0f} % are a class of another task')
        print(f'   by task that brought the class: {by}')
        return y, pred

    y, pred = naming(data.test, 'test')
    naming([x for t in range(T + 1) for x in data.task_images(t)[1]], 'held-out frames of the training recordings')
    pairs = collections.Counter((data.classes[a], data.classes[b]) for a, b in zip(y[pred != y], pred[pred != y]))
    print('most frequent wrong names (true -> said, share of the boxes of the true class):')
    for (a, b), n in pairs.most_common(8):
        print(f'   {a} -> {b}: {100 * n / (y == data.classes.index(a)).sum():.0f} %')
    acc = {data.classes[c]: 100 * (pred == y)[y == c].mean() for c in seen if (y == c).any()}
    worst = sorted(acc, key=acc.get)[:6]
    print('worst classes:', ', '.join(f'{c} {acc[c]:.0f} %' for c in worst))
