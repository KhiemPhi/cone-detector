"""Transported class memory: a second classifier built from statistics of the ResNet features, used in the same test pass.

Memory     per class the mean of its RoI features (stages 4 and 5 of the ResNet, 3072-d), and one pooled within-class scatter.
Transport  after every later task, a ridge map from the previous to the current ResNet features (pulled towards the identity) is
           fitted on the new task's images, and the stored means and scatter are carried through it. The previous ResNet weights
           are kept until that map is fitted, then replaced.
Readout    linear discriminant analysis. Its probabilities multiply those of the detector over the classes seen so far; background
           probability and total foreground probability stay those of the detector.
"""
import logging

import torch
from torchvision.ops import box_iou, roi_align

from models.faster_rcnn import read, test_size
from utils.toolkit import DEVICE, amp

MAX_BOXES, MAP_IMAGES, MAP_PROPOSALS = 300, 600, 32   # boxes per class; images and proposals per image for the map
SHRINKAGE, RIDGE = .5, .1


def roi_features(maps, boxes):
    """spatial mean of 7 x 7 RoIAlign on stages 4 and 5; boxes: list of (n, 4), one per image"""
    ids = torch.cat([torch.full((len(b), 1), i, device=b.device, dtype=b.dtype) for i, b in enumerate(boxes)])
    rois = torch.cat([ids, torch.cat(boxes)], 1)
    return torch.cat([torch.cat([roi_align(maps[k].float(), r, 7, scale, 2, True).mean((2, 3)) for k, scale in (('2', 1 / 16), ('3', 1 / 32))], 1)
                      for r in rois.split(1024)])


def _jitter(b):
    """one shifted and rescaled copy of every box, with an IoU between .5 and .75"""
    out = b.clone()
    for k in range(len(b)):
        w, h = b[k, 2] - b[k, 0], b[k, 3] - b[k, 1]
        for _ in range(20):
            scale, shift = .8 + .4 * torch.rand(2, device=b.device), (torch.rand(2, device=b.device) - .5) * .5
            cx, cy = (b[k, 0] + b[k, 2]) / 2 + shift[0] * w, (b[k, 1] + b[k, 3]) / 2 + shift[1] * h
            c = torch.stack([cx - scale[0] * w / 2, cy - scale[1] * h / 2, cx + scale[0] * w / 2, cy + scale[1] * h / 2])
            if .5 <= float(box_iou(c[None], b[k:k + 1])) < .75:
                out[k] = c
                break
    return out


class TransportedClassMemory:
    def __init__(self, args):
        self.args = args
        self.means, self.scatter, self.count, self.temperature, self.previous = {}, None, 0, 1., None

    def _maps(self, m, path, boxes, with_proposals=False):
        with amp():
            il, _ = m.transform([read(path)])
            h, w = il.image_sizes[0]
            maps = m.backbone.body(il.tensors)
            b = torch.tensor([b for _, *b in boxes], device=DEVICE, dtype=torch.float).reshape(-1, 4) * torch.tensor([w, h, w, h], device=DEVICE)
            if with_proposals:
                b = torch.cat([b, m.rpn(il, m.backbone.fpn(maps))[0][0][:MAP_PROPOSALS].float()])
        return il, b, maps

    @torch.no_grad()
    def update(self, m, items, held_out, classes, make_model):
        """m: detector after training on the task; items and held_out carry the labels of this task's classes"""
        m.eval()
        test_size(m, self.args)
        if self.previous is not None:
            self._transport(m, items, make_model)
        features, labels, count = [], [], dict.fromkeys(classes, 0)
        for path, boxes in items:
            chosen = [x for x in boxes if count[x[0]] < MAX_BOXES]
            if not chosen:
                continue
            _, b, maps = self._maps(m, path, chosen)
            features.append(roi_features(maps, [b]).cpu())
            for c, *_ in chosen:
                labels.append(c)
                count[c] += 1
            if min(count.values()) >= MAX_BOXES:
                break
        features, labels = torch.cat(features).double(), torch.tensor(labels)
        for c in classes:
            z = features[labels == c]
            if len(z) == 0:
                logging.warning(f'class memory: class {c} has no labelled box in this task and is left to the detector')
                continue
            self.means[c] = z.mean(0)
            r = z - self.means[c]
            self.scatter = r.T @ r if self.scatter is None else self.scatter + r.T @ r
            self.count += len(z)
        self.previous = {k: v.detach().cpu().clone() for k, v in m.backbone.body.state_dict().items()}
        self._calibrate(m, held_out)

    def _transport(self, m, items, make_model):
        old = make_model()
        old.backbone.body.load_state_dict(self.previous)
        old.eval()
        before, after = [], []
        for path, boxes in items[:MAP_IMAGES]:
            il, b, maps = self._maps(m, path, boxes, with_proposals=True)
            with amp():
                old_maps = old.backbone.body(il.tensors)
            before.append(roi_features(old_maps, [b]).cpu())
            after.append(roi_features(maps, [b]).cpu())
        del old
        torch.cuda.empty_cache()
        before, after = torch.cat(before).double(), torch.cat(after).double()
        ma, mb = before.mean(0), after.mean(0)
        a, b = before - ma, after - mb
        gram = a.T @ a
        ridge = RIDGE * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype)
        A = torch.linalg.solve(gram + ridge, a.T @ b + ridge)
        shift = mb - ma @ A
        r2 = float(1 - (before @ A + shift - after).pow(2).sum() / b.pow(2).sum())
        logging.info(f'class memory: transport map fitted on {len(before)} regions, R2 {r2:.3f}')
        self.means = {c: v @ A + shift for c, v in self.means.items()}
        self.scatter = A.T @ self.scatter @ A

    def _calibrate(self, m, held_out):
        """temperature of the readout: lowest negative log-likelihood on the held-out boxes of the current task"""
        classes, W, bias = self.readout()
        scores, target = [], []
        for path, boxes in held_out:
            boxes = [x for x in boxes if x[0] in self.means]
            if not boxes:
                continue
            _, b, maps = self._maps(m, path, boxes)
            scores.append((roi_features(maps, [torch.cat([b, _jitter(b)])]) @ W + bias).cpu())
            target += [classes.index(c) for c, *_ in boxes] * 2
        if not scores:
            return
        scores, target = torch.cat(scores), torch.tensor(target)
        grid = torch.logspace(0, 2, 41)
        nll = torch.stack([torch.nn.functional.cross_entropy(scores / t, target) for t in grid])
        self.temperature = float(grid[nll.argmin()])
        logging.info(f'class memory: {len(classes)} classes, temperature {self.temperature:.2f} from {len(target)} held-out boxes')

    def readout(self):
        classes = sorted(self.means)
        mu = torch.stack([self.means[c] for c in classes])
        S = self.scatter / max(self.count - len(classes), 1)
        S = (1 - SHRINKAGE) * S + SHRINKAGE * S.diagonal().mean() * torch.eye(len(S), dtype=S.dtype)
        W = torch.linalg.solve(S, mu.T)
        return classes, W.float().to(DEVICE), (-.5 * (mu * W.T).sum(1)).float().to(DEVICE)

    def attach(self, m):
        """fuses the memory into the detector's classifier until detach() is called"""
        classes, W, bias = self.readout()
        column = torch.tensor(classes, device=DEVICE) + 1
        seen, predictor = {}, m.roi_heads.box_predictor
        self.hooks = [m.backbone.body.register_forward_hook(lambda _, __, o: seen.__setitem__('maps', o)),
                      m.roi_heads.box_roi_pool.register_forward_pre_hook(lambda _, a: seen.__setitem__('boxes', a[1]))]
        detector = predictor.forward

        def fused(x):
            logits, deltas = detector(x)
            memory = torch.softmax((roi_features(seen['maps'], [b.float() for b in seen['boxes']]) @ W + bias) / self.temperature, 1)
            q = torch.softmax(logits.float(), 1)
            foreground = q[:, column].sum(1, keepdim=True)
            product = q[:, column] * memory
            q[:, column] = product / product.sum(1, keepdim=True).clamp(min=1e-12) * foreground
            return torch.log(q.clamp(min=1e-12)).to(logits.dtype), deltas
        predictor.forward = fused
        self.restore = lambda: setattr(predictor, 'forward', detector)

    def detach(self):
        self.restore()
        for h in self.hooks:
            h.remove()
