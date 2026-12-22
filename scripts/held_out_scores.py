"""mAP50 of a cone-native run on the held-out frames of the training sessions (never trained on), after every task: the set to choose
settings on, so that the test set is looked at for the final number only.
python scripts/held_out_scores.py <device> <run dir> [<run dir> ...]"""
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
from yolo.evaluation import score
for run in sys.argv[2:]:
    args = json.load(open(run + '/results.json'))['settings'] if os.path.exists(run + '/results.json') else None
    if args is None:
        print(run, 'has no results.json yet'); continue
    data, out = DataManager(args), []
    for t in range(data.nb_tasks):
        weights, state = f'{run}/runs/task{t + 1}/weights/last.pt', f'{run}/memory_task{t + 1}.pt'
        if not (os.path.exists(weights) and os.path.exists(state)):
            break
        seen = data.seen(t)
        items = [x for s in range(t + 1) for x in data.task_images(s)[1]]
        truth = [np.array([b for b in boxes if b[0] in seen], float).reshape(-1, 5) for _, boxes in items]
        memory = cn.ConeMemory()
        memory.__dict__.update(torch.load(state, weights_only=False))
        found = predict(YOLO(weights), items, args)
        f = cn.box_features([YOLO(weights).model.float().cuda().eval()], [(p, b[:, 1:5]) for (p, _), b in zip(items, found)], args['image_size'])[0]
        out.append(score(name_boxes(found, memory.probabilities(f, seen)['fused'], seen), truth, [seen])['mAP50'])
        print(os.path.basename(os.path.dirname(run)), 'held out, task', t + 1, out[-1], flush=True)
    print(os.path.basename(os.path.dirname(run)), 'held out', out, 'average', round(float(np.mean(out)), 2), flush=True)
