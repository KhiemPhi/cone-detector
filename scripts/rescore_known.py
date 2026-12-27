"""Scores finished cone-native runs again after every task, with and without "none of these" (yolo/cone_native.known, T = 2, the
setting chosen on the validation session). The reference of every class is measured here on the held-out frames of its task, as a
new run does when it writes the class, so that runs made before that was stored are scored the same way. Nothing is trained.
python scripts/rescore_known.py <device> <run dir> [<run dir> ...]"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
from ultralytics import YOLO
from yolo import cone_native as cn
from yolo.crop_memory import name_boxes
from yolo.data import DataManager
from yolo.detector import predict
from yolo.protocol_scores import step_scores
T = 2.
for run in sys.argv[2:]:
    args = json.load(open(run + '/results.json'))['settings']
    data, rows, ratios = DataManager(args), [], {}
    for t in range(data.nb_tasks):
        weights, state = f'{run}/runs/task{t + 1}/weights/last.pt', f'{run}/memory_task{t + 1}.pt'
        if not (os.path.exists(weights) and os.path.exists(state)):
            break
        seen, m = data.seen(t), cn.ConeMemory()
        m.__dict__.update(torch.load(state, weights_only=False))
        found = predict(YOLO(weights), data.test, args)
        f = cn.box_features([YOLO(weights).model.float().cuda().eval()], [(p, q[:, 1:5]) for (p, _), q in zip(data.test, found)], args['image_size'])[0]
        p = m.probabilities(f, seen)['fused']
        held = [(pth, [v for v in b if v[0] in m.means]) for pth, b in data.task_images(t)[1]]
        held = [x for x in held if x[1]]
        if held:
            h = cn.box_features([YOLO(weights).model.float().cuda().eval()], [(pth, np.array([v[1:] for v in b])) for pth, b in held], args['image_size'])[0]
            ratios.update(cn.far(m, h, np.array([v[0] for _, b in held for v in b])))
        k = cn.known(m, f, seen, T, ratios)
        # the name alone: share of the labelled objects whose best-scoring overlapping box (IoU >= .5) has the right first name
        rows.append([step_scores(name_boxes(found, p, seen), data, t)['mAP50'], step_scores(name_boxes(found, p * k[:, None], seen), data, t)['mAP50']])
        print(run.split('/')[-2], run.split('/')[-1], 'task', t + 1, rows[-1], flush=True)
    r = np.array(rows)
    json.dump(dict(run=r[:, 0].tolist(), known=r[:, 1].tolist(), T=T), open(run + '/rescore_known.json', 'w'))
    print(f'{run}: as run {r[:, 0].tolist()} final {r[-1, 0]} average {r[:, 0].mean():.2f} | with none-of-these {r[:, 1].tolist()} final {r[-1, 1]} average {r[:, 1].mean():.2f}', flush=True)
