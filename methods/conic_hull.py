"""Continual detector with conic-hull class memories. One Faster R-CNN; no image of an earlier task is kept.

Before task t   the current detector looks once at the new images: confident detections of old classes become labels, the new
                classes that fall into old cones are found, and the features of old-looking regions are recorded.
During task t   the detector losses, replay of features sampled from the old cones, a hold on the recorded features, and updates
                projected off the input directions that the earlier tasks use. No copy of the old detector is run.
After task t    the statistics of the new classes are written, and the class memory is carried into the new feature space.
"""
import logging
import math
import os

import torch
import torchvision

from methods.class_memory import TransportedClassMemory
from methods.cones import ConeMemory
from methods.projection import Projection, accumulate_moments
from methods.training import FeatureHold, train_task
from models.faster_rcnn import build, labelled_box_features, predict, proposals
from utils.evaluation import ap50, coco_ap
from utils.toolkit import DEVICE


def _boxes(labels):
    return torch.tensor([b[1:] for b in labels]).float().reshape(-1, 4)


class ConicHullDetector:
    def __init__(self, args, data):
        self.args, self.data, self.n_classes = args, data, len(data.classes)
        self.task, self.model, self.weights = -1, None, None
        self.cones, self.moments = ConeMemory(args['rays']), {}
        self.memory = TransportedClassMemory(args) if args['class_memory'] else None

    def _build(self):
        return build(self.args, self.n_classes)

    def _checkpoint(self, t):
        return os.path.join(self.args['log_dir'], f'task{t + 1}.pt')

    def _stored(self, t):
        if os.path.exists(self._checkpoint(t)):
            return self._checkpoint(t)
        return self.args.get('first_task') if t == 0 else None

    def _epochs(self, items):
        """small tasks get more epochs, so that every task runs at least min_iterations"""
        a = self.args
        epochs = a['epochs'] if self.task == 0 else a['epochs_later']
        return max(epochs, math.ceil(a['min_iterations'] / max(len(items) // a['batch_size'], 1)))

    # ------------------------------------------------------------------ training
    def incremental_train(self):
        self.task += 1
        t = self.task
        self.items, self.held_out = self.data.task_images(t)
        self.first, self.seen = self.data.tasks[t][0], self.data.tasks[t][-1] + 1   # classes known before and after the task
        logging.info(f'task {t + 1}: classes {self.first}-{self.seen - 1}, {len(self.items)} images')
        m = self.model = self._build()
        stored = self._stored(t)
        if stored:
            m.load_state_dict(torch.load(stored, map_location=DEVICE, weights_only=True))
            logging.info(f'task {t + 1}: detector loaded, not trained')
        elif t == 0:
            train_task(m, self.items, self._epochs(self.items), self.args, 'task 1')
        else:
            m.load_state_dict(self.weights)
            self._learn_next(m)
        self.weights = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if self.args['save'] and not stored:
            torch.save(self.weights, self._checkpoint(t))

    def _learn_next(self, m):
        a, t = self.args, self.task
        items = self._add_pseudo_labels(m) if a['pseudo_labels'] else self.items
        projection = Projection(m, self.moments, a['projection_energy']) if a['projection'] else None
        sampler = self.cones.sampler(self._look_alike_weights(m) if a['focus'] else None) if a['cone_replay'] else None
        hold = FeatureHold(m, self._record(m, items), a['hold_weight']) if a['feature_hold'] else None
        train_task(m, items, self._epochs(items), a, f'task {t + 1}', sampler, hold, projection)

    def _add_pseudo_labels(self, m):
        """old objects in the new images: class probability >= threshold on the top-100 proposals, per-class NMS, and no overlap
        with a labelled object"""
        items, added = [], 0
        for (path, labels), (_, _, prob, regressed) in zip(self.items, proposals(m, [p for p, _ in self.items], 100)):
            score, c = prob[:, 1:self.first + 1].max(1)
            keep = score >= self.args['pseudo_label_threshold']
            box, c, score = regressed[torch.arange(len(c)), c + 1][keep], c[keep], score[keep]
            keep = torchvision.ops.batched_nms(box, score, c, .5)
            box, c = box[keep], c[keep]
            if len(box):
                keep = (torchvision.ops.box_iou(box, _boxes(labels)).amax(1) < .5) & ((box[:, 2:] - box[:, :2]) > .005).all(1)
                box, c = box[keep], c[keep]
            items.append((path, list(labels) + [(int(k), *b.tolist()) for k, b in zip(c, box)]))
            added += len(box)
        logging.info(f'task {self.task + 1}: {added} pseudo-labels of old classes')
        return items

    def _look_alike_weights(self, m):
        """replay weight of every old class, 1 + N * (largest share of a new class that lies inside its cone), normalised"""
        features, labels = labelled_box_features(m, self.items)
        inside = self.cones.inside(features).float()
        share = torch.stack([inside[labels == c].mean(0) if (labels == c).any() else torch.zeros(self.first) for c in range(self.first, self.seen)])
        names = self.data.classes
        logging.info(f'task {self.task + 1}: look-alikes (new, old, share inside the old cone) '
                     + str([(names[self.first + j], names[c], round(float(share[j, c]), 2)) for j, c in (share >= .1).nonzero().tolist()]))
        w = 1 + self.first * share.amax(0)
        return w / w.sum()

    def _record(self, m, items):
        """per image: the proposals away from labelled new objects (IoU < .3) that lie inside an old cone, with their fc7 features"""
        record, held = [], 0
        for (_, labels), (box, fc7, _, _) in zip(items, proposals(m, [p for p, _ in items], self.args['hold_proposals'])):
            new = _boxes([b for b in labels if b[0] >= self.first])
            if len(new) and len(box):
                keep = torchvision.ops.box_iou(box, new).amax(1) < .3
                box, fc7 = box[keep], fc7[keep]
            if len(box):
                keep = self.cones.inside(fc7).any(1)
                box, fc7 = box[keep], fc7[keep]
            record.append((box, fc7.half()))
            held += len(box)
        logging.info(f'task {self.task + 1}: {held} regions recorded')
        return record

    # ------------------------------------------------------------------ evaluation and memory
    def _score(self):
        d, first = self.data, len(self.data.tasks[0])
        predictions = predict(self.model, d.test_paths, self.args)
        ap = ap50(predictions, d.ground_truth, self.seen)
        out = dict(mAP50=round(float(ap.mean()), 2), by_task=[round(float(ap[c[0]:c[-1] + 1].mean()), 2) for c in d.tasks[:self.task + 1]],
                   AP50={d.classes[c]: round(float(v), 2) for c, v in enumerate(ap)})
        if self.args['dataset'] == 'coco2017':
            out['coco'] = coco_ap(predictions, d.test_ids, d.source, first, self.seen)
        return out

    def eval_task(self):
        out = dict(task=self.task + 1, classes_seen=self.seen, images=len(self.items))
        # box-head statistics of the new classes are read before the test pass changes the input size
        self.new_features = None if self.task + 1 == self.data.nb_tasks else labelled_box_features(self.model, self.items)
        out['detector'] = self._score()
        self._log('detector', out['detector'])
        if self.memory is not None:
            self.memory.update(self.model, self.items, self.held_out, self.data.tasks[self.task], self._build)
            self.memory.attach(self.model)
            out['memory'] = self._score()
            self.memory.detach()
            self._log('with class memory', out['memory'])
        return out

    def _log(self, name, r):
        logging.info(f"after task {self.task + 1}, {name}: mAP50 {r['mAP50']:.2f}, by task {r['by_task']}" + (f", COCO {r['coco']}" if 'coco' in r else ''))

    def after_task(self):
        t = self.task
        self.model = None
        torch.cuda.empty_cache()
        if t + 1 == self.data.nb_tasks:
            return
        self.cones.write(*self.new_features, self.data.tasks[t])
        self.new_features = None
        if self.args['projection'] and not all(self._stored(k) for k in range(t + 1, self.data.nb_tasks)):
            accumulate_moments(self.moments, self.weights, self.items, self.args, self.n_classes)
