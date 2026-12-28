"""Final detector of a class-aware run (main_yolo.py) on the held-out images of all its tasks: for choosing settings without the test set.
python scripts/held_out_score.py <config> [<config> ...]"""
import os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1'); sys.path.insert(0, '.')
import numpy as np
from ultralytics import YOLO
from main_yolo import load_settings
from yolo.data import DataManager
from yolo.detector import predict
from yolo.protocol_scores import step_scores
for c in sys.argv[1:]:
    s = dict(load_settings(['--config', c]), current_seed=0); d = DataManager(s); T = d.nb_tasks
    d.test = [x for t in range(T) for x in d.task_images(t)[1]]; d.__dict__['ground_truth'] = [np.array(b, float).reshape(-1, 5) for _, b in d.test]
    w = f"logs/yolo26n/{s['dataset']}/{s['split']}/{s['prefix']}/seed0/runs/task{T}/weights/last.pt"
    r = step_scores(predict(YOLO(w), d.test, s, d.seen(T - 1)), d, T - 1)
    print(c, len(d.test), 'held-out images, mAP50', round(r['mAP50'], 2), r['mAP50_by_task'], flush=True)
