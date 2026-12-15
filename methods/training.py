"""Training of one task: the Faster R-CNN losses and the terms that keep the old classes."""
import logging
import time

import torch

from utils.data import loader
from utils.toolkit import DEVICE, amp


class Decorrelation:
    """spreads the box-head features over more directions: |M|_F^2 / tr(M)^2, the inverse effective rank of their second moment M"""

    def __init__(self, m, weight):
        self.weight, self.features = weight, {}
        head = m.roi_heads.box_head
        self.hooks = [layer.register_forward_hook(self._hook(k)) for k, layer in (('fc6', head.fc6), ('fc7', head.fc7))] if weight > 0 else []

    def _hook(self, k):
        def f(layer, _, out):
            if layer.training and k not in self.features:   # first call of the step: the sampled training regions
                self.features[k] = out
        return f

    def __call__(self):
        loss = 0.
        for h in self.features.values():
            h = h.float().relu()
            M = h.T @ h / len(h)
            loss = loss + M.pow(2).sum() / torch.trace(M).pow(2).clamp(min=1e-8)
        self.features.clear()
        return self.weight * loss

    def remove(self):
        for h in self.hooks:
            h.remove()


class FeatureHold:
    """keeps the fc7 features of recorded regions where they were before the task. record: per training image (boxes, features)"""

    def __init__(self, m, record, weight):
        self.m, self.record, self.weight, self.state = m, record, weight, {}
        self.hooks = [m.backbone.register_forward_hook(lambda _, __, o: self.state.__setitem__('maps', o)),
                      m.transform.register_forward_hook(lambda _, __, o: self.state.__setitem__('sizes', o[0].image_sizes))]

    def __call__(self, targets):
        boxes, recorded = [], []
        for t, (h, w) in zip(targets, self.state['sizes']):
            b, f = self.record[int(t['index'])]
            if bool(t['flip']) or not len(b):   # recorded on the unflipped image
                boxes.append(torch.zeros(0, 4, device=DEVICE))
                continue
            boxes.append(b.to(DEVICE) * torch.tensor([w, h, w, h], device=DEVICE).float())
            recorded.append(f)
        if not recorded:
            return 0.
        heads = self.m.roi_heads
        now = heads.box_head(heads.box_roi_pool(self.state['maps'], boxes, self.state['sizes'])).float()
        before = torch.cat(recorded).to(DEVICE).float()
        return self.weight * ((now - before).pow(2).sum(1) / before.pow(2).sum(1).clamp(min=1e-6)).mean()

    def remove(self):
        for h in self.hooks:
            h.remove()


def train_task(m, items, epochs, args, tag, sampler=None, hold=None, projection=None):
    """SGD with warm-up and two learning-rate steps. sampler: cone replay; hold: FeatureHold; projection: protected updates"""
    data = loader(items, args['batch_size'], args['num_workers'])
    params = [p for p in m.parameters() if p.requires_grad]
    lr = args['lr'] * args['batch_size'] / 16
    opt = torch.optim.SGD(params, lr=lr, momentum=.9, weight_decay=1e-4, fused=True)
    total = epochs * len(data)
    drops = (int(total * 2 / 3), int(total * 8 / 9))
    spread = Decorrelation(m, args['decorrelation'])
    m.train()
    it, start = 0, time.time()
    for epoch in range(epochs):
        for xs, targets in data:
            for g in opt.param_groups:
                g['lr'] = lr * min(1., (it + 1) / 500) * .1 ** sum(it >= s for s in drops)
            xs = [x.to(DEVICE) for x in xs]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            with amp():
                loss = sum(m(xs, targets).values())
                if hold is not None:
                    loss = loss + hold(targets)
                if sampler is not None:
                    z, y = sampler(args['replay_samples'])
                    loss = loss + args['replay_weight'] * torch.nn.functional.cross_entropy(m.roi_heads.box_predictor.cls_score(z.to(DEVICE)).float(), y.to(DEVICE))
            loss = loss + spread()
            if projection is not None:
                projection.before_step()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.)
            opt.step()
            it += 1
            if projection is not None:
                projection.after_step()
        logging.info(f'{tag} epoch {epoch + 1}/{epochs} loss {loss.item():.3f} [{time.time() - start:.0f}s]')
    spread.remove()
    if hold is not None:
        hold.remove()
