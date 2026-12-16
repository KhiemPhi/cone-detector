"""Transported class memory on the YOLO neck (see methods/class_memory.py for the Faster R-CNN version).

Means and one pooled scatter of 448-d neck features; after every task a ridge map from the previous to the current detector carries
them over. Classes that return with labels are merged (count-weighted mean). The readout multiplies the class scores of the detector
over the classes seen so far; the summed score of a box stays that of the detector.
"""
import logging

import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

from utils.toolkit import DEVICE
from yolo.detector import Neck, roi_features, to_xyxy

MAX_BOXES, MAP_IMAGES, MAP_PROPOSALS = 300, 600, 32   # boxes per class and task; images and proposals per image for the map
SHRINKAGE, RIDGE = .5, .1


def _jitter(b):
    """one shifted and rescaled copy of every box, with an IoU between .5 and .75"""
    out = b.clone()
    for k in range(len(b)):
        size, centre = b[k, 2:] - b[k, :2], (b[k, :2] + b[k, 2:]) / 2
        for _ in range(20):
            scale, shift = .8 + .4 * torch.rand(2), (torch.rand(2) - .5) * .5
            c = torch.cat([centre + shift * size - scale * size / 2, centre + shift * size + scale * size / 2])
            if .5 <= float(box_iou(c[None], b[k:k + 1])) < .75:
                out[k] = c
                break
    return out


class TransportedClassMemory:
    def __init__(self, size):
        self.size, self.means, self.counts, self.scatter, self.total, self.temperature = size, {}, {}, None, 0, 1.

    @torch.no_grad()
    def update(self, model, previous, items, held_out):
        """model: detector after the task; previous: checkpoint of the detector before it (None for the first task)"""
        with Neck(model, self.size) as neck:
            if previous is not None and self.means:
                self._transport(neck, previous, items)
            features, labels, count = [], [], {}
            for path, boxes in items:
                chosen = [b for b in boxes if count.get(b[0], 0) < MAX_BOXES]
                if chosen:
                    features.append(neck(path, [b[1:] for b in chosen])[0].cpu())
                    for b in chosen:
                        labels.append(b[0])
                        count[b[0]] = count.get(b[0], 0) + 1
            features, labels = torch.cat(features).double(), torch.tensor(labels)
            for c in sorted(count):
                z = features[labels == c]
                mean, n, n0 = z.mean(0), len(z), self.counts.get(c, 0)
                r = z - mean
                self.scatter = r.T @ r if self.scatter is None else self.scatter + r.T @ r
                self.means[c] = (n0 * self.means[c] + n * mean) / (n0 + n) if n0 else mean
                self.counts[c] = n0 + n
                self.total += n
            self._calibrate(neck, held_out)

    def _transport(self, neck, previous, items):
        before, after = [], []
        with Neck(YOLO(previous), self.size) as old:
            for path, boxes in items[:MAP_IMAGES]:
                new, b = neck(path, [b[1:] for b in boxes], MAP_PROPOSALS)
                if len(b):
                    after.append(new.cpu())
                    before.append(old(path, b.cpu().numpy())[0].cpu())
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

    def _calibrate(self, neck, held_out):
        """temperature with the lowest negative log-likelihood on the held-out boxes of the current task"""
        classes, W, bias = self.readout()
        scores, target = [], []
        for path, boxes in held_out:
            boxes = [b for b in boxes if b[0] in self.means]
            if boxes:
                b = torch.tensor(np.asarray([b[1:] for b in boxes], np.float32))
                scores.append((neck(path, torch.cat([b, _jitter(b)]).numpy())[0] @ W + bias).cpu())
                target += [classes.index(b[0]) for b in boxes] * 2
        if scores:
            scores, target = torch.cat(scores), torch.tensor(target)
            grid = torch.logspace(0, 4, 81)
            nll = torch.stack([torch.nn.functional.cross_entropy(scores / t, target) for t in grid])
            self.temperature = float(grid[nll.argmin()])
            logging.info(f'class memory: {len(classes)} classes, temperature {self.temperature:.2f} from {len(target)} held-out boxes')

    def readout(self):
        classes = sorted(self.means)
        mu = torch.stack([self.means[c] for c in classes])
        S = self.scatter / max(self.total - len(classes), 1)
        S = (1 - SHRINKAGE) * S + SHRINKAGE * S.diagonal().mean() * torch.eye(len(S), dtype=S.dtype)
        W = torch.linalg.solve(S, mu.T)
        return classes, W.float().to(DEVICE), (-.5 * (mu * W.T).sum(1)).float().to(DEVICE)

    def __enter__(self):
        """fuses the memory into the 300 best anchors of every image. The patch is on the class because ultralytics' predictor
        runs its own copy of the model."""
        classes, W, bias = self.readout()
        column, temperature, inference = torch.tensor(classes, device=DEVICE), self.temperature, Detect._inference
        self.inference = inference

        def fused(head, x):
            y = inference(head, x)
            box, score, out = y[:, :4], y[:, 4:], torch.zeros_like(y[:, 4:])
            for i in range(len(y)):
                known = score[i][column]
                top = known.max(0)[0].topk(min(300, known.shape[1]))[1]
                b = box[i][:, top].T
                b = b if head.end2end else to_xyxy(b)
                memory = torch.softmax((roi_features([m[i:i + 1] for m in x['feats']], b.float()) @ W + bias) / temperature, 1)
                detector = known[:, top].T.float()
                product = detector * memory
                product *= detector.sum(1, keepdim=True) / product.sum(1, keepdim=True).clamp(min=1e-12)
                out[i][column[:, None], top[None]] = product.clamp(max=1).T.to(out.dtype)
            return torch.cat([box, out], 1)
        Detect._inference = fused
        return self

    def __exit__(self, *_):
        Detect._inference = self.inference
