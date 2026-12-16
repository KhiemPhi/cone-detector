"""COCO-style 101-point average precision. Predictions: one (n, 6) array per image, [class, x1, y1, x2, y2 (relative), score].

These numbers are not interchangeable with utils/evaluation.py, which uses the all-point area and ignores difficult objects.
"""
import numpy as np

THRESHOLDS = np.linspace(.5, .95, 10)


def box_iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = [(x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]) for x in (a, b)]
    return inter / (area[0][:, None] + area[1][None] - inter + 1e-9)


def average_precision(predictions, ground_truth, classes):
    """{class: (AP at IoU .5, mean AP over IoU .5:.95)}; classes without a test object are left out"""
    out = {}
    for c in classes:
        objects = [g[g[:, 0] == c, 1:5] for g in ground_truth]
        n = sum(map(len, objects))
        if not n:
            continue
        found = sorted(((r[5], i, r[1:5]) for i, p in enumerate(predictions) for r in p[p[:, 0] == c]), key=lambda x: -x[0])
        ious = [box_iou(b[None], objects[i])[0] if len(objects[i]) else None for _, i, b in found]
        aps = []
        for threshold in THRESHOLDS:
            used, hit = [np.zeros(len(g), bool) for g in objects], np.zeros(len(found))
            for k, (_, i, _) in enumerate(found):
                if ious[k] is None:
                    continue
                free = np.where(used[i], -1, ious[k])
                j = free.argmax()
                if free[j] >= threshold:
                    hit[k] = used[i][j] = True
            tp = np.cumsum(hit)
            recall, precision = tp / n, tp / (np.arange(len(tp)) + 1)
            if len(precision):
                precision = np.maximum.accumulate(precision[::-1])[::-1]
            at = np.searchsorted(recall, np.linspace(0, 1, 101))
            aps.append(np.where(at < len(tp), np.append(precision, 0)[np.minimum(at, len(tp))], 0).mean())
        out[c] = (aps[0], float(np.mean(aps)))
    return out


def score(predictions, ground_truth, tasks):
    """percent over all classes of `tasks`, and mAP50 of the classes first seen in each task (null if none)"""
    ap = average_precision(predictions, ground_truth, sorted(sum(tasks, [])))
    by_task = [[ap[c][0] for c in t if c in ap] for t in tasks]
    return dict(mAP50=round(100 * float(np.mean([v[0] for v in ap.values()])), 2), mAP=round(100 * float(np.mean([v[1] for v in ap.values()])), 2),
                mAP50_by_task=[round(100 * float(np.mean(v)), 2) if v else None for v in by_task])
