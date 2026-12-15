"""Average precision. Predictions: one (n, 6) array per image, [class, x1, y1, x2, y2 (relative), score]."""
import contextlib
import io

import numpy as np


def _iou(b, g):
    inter = np.clip(np.minimum(b[2:], g[:, 2:]) - np.maximum(b[:2], g[:, :2]), 0, None).prod(1)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - inter + 1e-12)


def _area(scores, hits, n_objects):
    """all-point area under the precision-recall curve; hits: 1 true, 0 false, -1 ignored (difficult object)"""
    if not n_objects or not len(scores):
        return 0.
    tp = np.asarray(hits, float)[np.argsort(-np.asarray(scores))]
    tp = tp[tp >= 0]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall, precision = ctp / n_objects, ctp / np.maximum(ctp + cfp, 1e-9)
    r, p = np.concatenate([[0], recall, [1]]), np.concatenate([[0], precision, [0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    i = np.flatnonzero(r[1:] != r[:-1])
    return float(((r[i + 1] - r[i]) * p[i + 1]).sum())


def ap50(predictions, ground_truth, n_classes):
    """AP at IoU .5 of every class, in percent (VOC all-point protocol, difficult objects ignored)"""
    out = []
    for c in range(n_classes):
        scores, hits, n_objects = [], [], 0
        for p, (gc, gb, gd) in zip(predictions, ground_truth):
            m = gc == c
            g, difficult = gb[m], gd[m]
            n_objects += int((~difficult).sum())
            used = np.zeros(len(g), bool)
            q = p[p[:, 0] == c]
            for r in q[np.argsort(-q[:, 5])]:
                hit = 0
                if len(g):
                    iou = _iou(r[1:5], g)
                    k = int(iou.argmax())
                    if iou[k] >= .5:
                        hit = -1 if difficult[k] else (0 if used[k] else 1)
                        used[k] |= hit == 1
                scores.append(r[5])
                hits.append(hit)
        out.append(100 * _area(scores, hits, n_objects))
    return np.array(out)


def coco_ap(predictions, ids, source, n_first, n_seen):
    """COCO AP, AP50 and AP75 (pycocotools) over the classes seen so far, the first task's classes, and the later ones"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    cats = source.category_ids
    groups = dict(all=cats[:n_seen], first_task=cats[:n_first])
    if n_seen > n_first:
        groups['later_tasks'] = cats[n_first:n_seen]
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(source.gt_file)
        det = []
        for p, i in zip(predictions, ids):
            w, h = gt.imgs[i]['width'], gt.imgs[i]['height']
            det += [dict(image_id=i, category_id=cats[int(c)], bbox=[x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h], score=float(s))
                    for c, x1, y1, x2, y2, s in p]
        if not det:
            return {k: dict(AP=0., AP50=0., AP75=0.) for k in groups}
        dt = gt.loadRes(det)
        for k, cs in groups.items():
            e = COCOeval(gt, dt, 'bbox')
            e.params.imgIds, e.params.catIds = list(ids), cs
            e.evaluate(); e.accumulate(); e.summarize()
            out[k] = dict(zip(('AP', 'AP50', 'AP75'), (round(100 * float(v), 2) for v in e.stats[:3])))
    return out
