"""Standard continual learning on the same YOLO26n, for comparison: no cones, one class-aware detector, all classes in the head from the start.

distill   nothing stored but the previous detector: its confident detections of old classes become labels (threshold as cone-native), and at every
          point its class probabilities and box outputs for old classes are matched (weighted by its confidence), on both assignment branches; old classes
          get no background loss from the new pictures
replay    `replay_share` of the pictures of every task are kept with their labels, balanced over the classes, and mixed into later tasks;
          they are repeated to make up about half of every epoch; the previous detector labels old objects in the new pictures"""
import logging
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from yolo.learners import Plain


class DistillLoss:
    def __init__(self, base, previous, old, weight):
        self.base, self.old, self.weight = base, torch.tensor(sorted(old)), weight
        self.teacher = YOLO(previous).model.float().cuda().eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.log = []
        is_old, plain = torch.zeros(base.one2many.nc, dtype=torch.bool, device='cuda'), torch.nn.BCEWithLogitsLoss(reduction='none')
        is_old[self.old] = True
        for branch in (base.one2many, base.one2one):              # new pictures say nothing about old classes: no "not there" for them, only the previous detector's word
            branch.bce = lambda p, t: plain(p, t) * ~(is_old & (t == 0))

    def update(self):
        if hasattr(self.base, 'update'):
            self.base.update()

    def __getattr__(self, k):
        return getattr(self.__dict__['base'], k)

    def __call__(self, preds, batch):
        loss, items = self.base(preds, batch)
        if not torch.is_grad_enabled():
            return loss, items
        with torch.no_grad():
            self.teacher.model[-1].training = True                # raw outputs of both branches, without touching the batch statistics
            was = self.teacher(batch['img'])
            self.teacher.model[-1].training = False
        old, total = self.old.cuda(), 0.
        for branch in ('one2many', 'one2one'):
            n, w = preds[branch], was[branch]
            t, s = w['scores'].float()[:, old].sigmoid(), n['scores'].float()[:, old]
            sure = t.amax(1)                                      # (images, points)
            focus = t ** 2 + s.detach().sigmoid() ** 2            # points and classes where either of them sees something
            total = total + (F.binary_cross_entropy_with_logits(s, t, reduction='none') * focus).sum() / sure.sum().clamp(min=1.)
            total = total + ((n['boxes'].float() - w['boxes'].float()).abs().mean(1) * sure).sum() / sure.sum().clamp(min=1.)
        self.log.append(float(total.detach()))
        extra = self.weight * total * len(batch['img'])           # the detection loss is a sum over the pictures
        return torch.cat([loss, extra[None]]) if loss.ndim else loss + extra, items


class Distill(Plain):
    def trainer(self):
        if not self.previous:
            return None
        previous, old, weight = self.previous, self.data.seen(self.t - 1), self.args.get('distill_weight', 1.)

        class Trainer(DetectionTrainer):
            def _setup_train(self, *a, **k):
                super()._setup_train(*a, **k)
                self.model.criterion = c = DistillLoss(self.model.init_criterion(), previous, old, weight)
                self.add_callback('on_train_epoch_end', lambda t: (logging.info(f'  epoch {t.epoch + 1}: distillation {np.mean(c.log):.3f}'), c.log.clear()))
        return Trainer


class Replay(Plain):
    def __init__(self, args, data):
        super().__init__(args, data)
        self.stored, self.task_images = [], data.task_images
        data.task_images = lambda t: (self.task_images(t)[0] + (self.stored if t == self.t else []), self.task_images(t)[1])

    def trainer(self):
        """called when the dataset of the task is written: the stored pictures are linked several times, so that they are about half of every epoch"""
        new = len([x for x in self.task_images(self.t)[0] if x[1]])
        root = os.path.join(self.args['log_dir'], 'data', f'task{self.t + 1}', 'train')
        for k in range(1, max(1, round(new / len(self.stored))) if self.stored else 1):
            for path, _ in self.stored:
                name, end = os.path.splitext(os.path.basename(path))
                link = f'{root}/images/{name}__again{k}{end}'
                if not os.path.lexists(link):
                    os.symlink(os.path.realpath(path), link)
                shutil.copy(f'{root}/labels/{name}.txt', f'{root}/labels/{name}__again{k}.txt')
        logging.info(f"task {self.t + 1}: {len(os.listdir(root + '/images'))} pictures per epoch, {new} of them new")
        return None

    def after_task(self):
        items = [x for x in self.task_images(self.t)[0] if x[1]]
        want, g, left = max(1, round(self.args['replay_share'] * len(items))), np.random.default_rng(self.t), {}
        for i in g.permutation(len(items)):
            for c in {v[0] for v in items[i][1]}:
                left.setdefault(c, []).append(i)
        chosen, classes = [], sorted(left)
        while len(chosen) < want and any(left.values()):          # one picture per class in turn
            for c in classes:
                while left[c] and left[c][-1] in chosen:
                    left[c].pop()
                if left[c] and len(chosen) < want:
                    chosen.append(left[c].pop())
        self.stored += [items[i] for i in chosen]
        logging.info(f'task {self.t + 1}: {len(chosen)} pictures kept, {len(self.stored)} in the store')
