"""Scores of one step of a protocol, the same for every method.

step_scores   yolo/evaluation.py `score` (all test images, all classes seen so far), and for the master stream also
  by_dataset    mAP50 on the test images of one dataset, over its classes seen so far (null: none yet)
  dataset_mean  mean of by_dataset over the datasets trained on so far: every dataset counts the same, however many classes it has
  pooled        mAP50 over all seen classes on the test images of the datasets trained on so far: a class that is found in images of
                another dataset costs precision here, but not in by_dataset
"""
import os
import re

import numpy as np

from yolo.evaluation import average_precision, score

MASTER = ['lab', 'core50', 'gc6d', 'instrument28']


def learned(data, t, predict):
    """{'all', 'new'}: mAP50 on the held-out images of task t (recordings it was trained on), over the classes in them / those new in task t.
    Low values mean that the task was not learned, which forgetting cannot explain. predict() reads data.test."""
    test, data.test = data.test, data.task_images(t)[1]
    try:
        found = predict()
        truth = [np.array(boxes, float).reshape(-1, 5) for _, boxes in data.test]
    finally:
        data.test = test
    ap = average_precision(found, truth, data.seen(t))
    mean = lambda v: round(100 * float(np.mean(v)), 2) if v else None
    return dict(all=mean([v[0] for v in ap.values()]), new=mean([ap[c][0] for c in data.tasks[t] if c in ap]))


def step_scores(predictions, data, t):
    out = score(predictions, data.ground_truth, data.tasks[:t + 1])
    if '/master_' not in data.test[0][0]:
        return out
    origin, seen = [re.search(r'__color_([a-z0-9]+)_', os.path.basename(p)).group(1) for p, _ in data.test], set(data.seen(t))

    def on(datasets):
        k = [i for i, o in enumerate(origin) if o in datasets]
        truth = [data.ground_truth[i] for i in k]
        ap = average_precision([predictions[i] for i in k], truth, sorted({int(c) for g in truth for c in g[:, 0]} & seen))
        return round(100 * float(np.mean([v[0] for v in ap.values()])), 2) if ap else None
    trained = MASTER if data.nb_tasks == 1 else MASTER[:t + 1]        # one task: joint training
    out['by_dataset'] = {d: on([d]) for d in MASTER}
    out['dataset_mean'] = round(float(np.mean([out['by_dataset'][d] for d in trained if out['by_dataset'][d] is not None])), 2)
    out['pooled'] = on(trained)
    return out
