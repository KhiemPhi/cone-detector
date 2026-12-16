"""The two continual YOLO26 detectors and the plain one (fine-tuning; joint training with split 'joint')."""
import logging
import os

import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from yolo.class_memory import TransportedClassMemory
from yolo.data import write_dataset
from yolo.detector import predict, train_detector
from yolo.evaluation import box_iou, score


def finished(weights):
    """last.pt is written after every epoch; ultralytics sets its epoch to -1 when the training is complete"""
    return torch.load(weights, map_location='cpu', weights_only=False)['epoch'] == -1


class Plain:
    """one detector over all classes, trained on the labels of each task in turn"""
    single_class = False

    def __init__(self, args, data):
        self.args, self.data, self.t, self.weights = args, data, -1, None

    def incremental_train(self):
        self.t += 1
        self.train_items, self.held_out = self.data.task_images(self.t)
        self.previous, name = self.weights, f'task{self.t + 1}'
        self.weights = os.path.abspath(os.path.join(self.args['log_dir'], 'runs', name, 'weights', 'last.pt'))
        if os.path.exists(self.weights) and finished(self.weights):
            logging.info(f'task {self.t + 1}: detector found, training skipped')
        else:
            extra = self.pseudo_labels() if self.previous and self.args['method'] != 'plain' else {}
            file = write_dataset(os.path.join(self.args['log_dir'], 'data', name), self.train_items, self.held_out, self.data.classes, extra, self.single_class)
            train_detector(self.args, file, self.previous or self.args['init'], self.args['log_dir'], name, self.trainer())
        self.model = YOLO(self.weights)

    def trainer(self):
        return None

    def pseudo_labels(self):
        """confident detections of the previous detector that overlap no given label"""
        items, out, old = self.train_items, {}, self.data.seen(self.t - 1)
        found = predict(YOLO(self.previous), items, self.args, None if self.single_class else old, self.args['pseudo_label_threshold'])
        for (path, boxes), p in zip(items, found):
            if self.single_class and not boxes:
                continue
            if len(p) and not self.single_class:
                t = torch.tensor(p).float()
                p = p[batched_nms(t[:, 1:5], t[:, 5], t[:, 0].long(), .5).numpy()]
            if len(p) and boxes:
                p = p[box_iou(p[:, 1:5], np.array([b[1:] for b in boxes])).max(1) < .5]
            out[path] = [tuple(r[:5]) for r in p]
        logging.info(f'task {self.t + 1}: {sum(map(len, out.values()))} pseudo-labels')
        return out

    def score(self, predictions):
        return score(predictions, self.data.ground_truth, self.data.tasks[:self.t + 1])

    def eval_task(self):
        return dict(detector=self.score(predict(self.model, self.data.test, self.args, self.data.seen(self.t))))

    def after_task(self):
        pass


class CropClassifier(Plain):
    """class-agnostic YOLO26 + class memory on a frozen image encoder. Two networks; stores statistics only."""
    single_class = True

    def __init__(self, args, data):
        super().__init__(args, data)
        from yolo.crop_memory import CropEncoder, CropMemory
        self.encoder = CropEncoder(args['encoder'], args['crop_padding'])
        self.memory = CropMemory(self.encoder.dim, args['rays'])

    def eval_task(self):
        from yolo.crop_memory import name_boxes
        seen, test = self.data.seen(self.t), self.data.test
        self.memory.write(self.encoder([(p, [b[1:] for b in boxes]) for p, boxes in self.train_items]),
                          np.array([b[0] for _, boxes in self.train_items for b in boxes]))
        found = predict(self.model, test, self.args)
        p = self.memory.probabilities(self.encoder([(path, f[:, 1:5]) for (path, _), f in zip(test, found)]), seen)
        out = {k: self.score(name_boxes(found, v, seen)) for k, v in p.items()}
        objects = [np.c_[np.zeros(len(g)), g[:, 1:]] for g in (g[np.isin(g[:, 0], seen)] for g in self.data.ground_truth)]
        out['boxes_only'] = {k: v for k, v in score(found, objects, [[0]]).items() if k != 'mAP50_by_task'}
        return out


class EndToEnd(Plain):
    """a single YOLO26: pseudo-labels, transported class memory, and optionally projection and cone replay"""

    def __init__(self, args, data):
        super().__init__(args, data)
        from yolo.protection import ReplayFeatures
        self.memory, self.moments = TransportedClassMemory(args['image_size']), {}
        self.replay = ReplayFeatures(args['image_size'], args['replay_rays'])

    def trainer(self):
        if not (self.args['projection'] or self.args['cone_replay']):
            return None
        from yolo.protection import protected_directions, protected_trainer
        return protected_trainer(protected_directions(self.moments, self.args['projection_energy']) if self.moments else {},
                                 self.replay.samplers() if self.replay.labels else [], self.args['replay_samples'], self.args['replay_weight'])

    def eval_task(self):
        out = super().eval_task()
        self.memory.update(self.model, self.previous, self.train_items, self.held_out)
        with self.memory:
            out['memory'] = super().eval_task()['detector']
        return out

    def after_task(self):
        from yolo.protection import accumulate_moments
        if self.args['projection']:
            accumulate_moments(self.moments, self.weights, self.train_items, self.args['image_size'])
        if self.args['cone_replay']:
            self.replay.write(self.weights, self.train_items)


LEARNERS = dict(plain=Plain, crop_classifier=CropClassifier, end_to_end=EndToEnd)
