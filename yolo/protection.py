"""Protected updates and cone replay for YOLO26.

Projection   second moments of the input of every ordinary convolution are accumulated over the tasks; each optimizer step is projected
             off the leading directions that hold a share `energy` of it. Batch norm is frozen while the projection is active.
Cone replay  synthetic inputs of the last classification convolution of each level, drawn from the cones of the old classes.

NOT EXEMPLAR-FREE: ReplayFeatures keeps the class-branch features of up to 300 objects per class and task and fits the cones again
before every task. This is how the reported runs were made. Features of earlier tasks are not transported to the current detector.
"""
import logging

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from methods.cones import spherical_rays
from utils.toolkit import DEVICE
from yolo.detector import STRIDES, letterbox

MAX_OBJECTS = 300


def protected_layers(net):
    """ungrouped convolutions, without the prediction layers and the one-to-one branch"""
    head = net.model[-1]
    last = {id(x[-1]) for x in [*head.cv2, *head.cv3]}
    return {n: m for n, m in net.named_modules() if isinstance(m, torch.nn.Conv2d) and m.groups == 1 and id(m) not in last
            and 'one2one' not in n and 'dfl' not in n}


@torch.no_grad()
def accumulate_moments(moments, weights, items, size, n_images=1000):
    net = YOLO(weights).model.to(DEVICE).eval()

    def hook(name, layer):
        def f(_, inp):
            for x in inp[0].float():
                u = F.unfold(x[None], layer.kernel_size, dilation=layer.dilation, padding=layer.padding, stride=layer.stride)[0].T
                if layer.bias is not None:
                    u = torch.cat([u, torch.ones(len(u), 1, device=u.device)], 1)
                moments[name] = moments.get(name, 0) + (u.T @ u).double()
        return f
    for name, layer in protected_layers(net).items():
        layer.register_forward_pre_hook(hook(name, layer))
    for k in np.random.default_rng(0).permutation(len(items))[:n_images]:
        net(letterbox(items[k][0], size)[0][None].to(DEVICE))


def protected_directions(moments, energy):
    out, share = {}, []
    for name, moment in moments.items():
        ev, U = torch.linalg.eigh(moment.cpu())
        ev, U = ev.flip(0).clamp(min=0), U.flip(1).float()
        k = min(int(torch.searchsorted((ev.cumsum(0) / ev.sum()).float(), torch.tensor(energy))) + 1, U.shape[1])
        out[name] = U[:, :k].contiguous()
        share.append(k / U.shape[1])
    logging.info(f'projection: energy {energy}, protected share of the input directions {np.mean(share):.3f} (mean over {len(share)} layers)')
    return out


class ReplayFeatures:
    def __init__(self, size, n_rays):
        self.size, self.k, self.features, self.labels = size, n_rays, [[] for _ in STRIDES], []

    @torch.no_grad()
    def write(self, weights, items):
        """input of the last class convolution of every level at the centre of the labelled objects"""
        net = YOLO(weights).model.to(DEVICE).eval()
        head, maps, count = net.model[-1], {}, {}
        for level in range(len(STRIDES)):
            head.cv3[level][-1].register_forward_pre_hook(lambda _, a, level=level: maps.__setitem__(level, a[0][0]))
        for path, boxes in items:
            boxes = [b for b in boxes if count.get(b[0], 0) < MAX_OBJECTS]
            if not boxes:
                continue
            x, (w, h, px, py) = letterbox(path, self.size)
            net(x[None].to(DEVICE))
            for c, x1, y1, x2, y2 in boxes:
                cx, cy = (x1 + x2) / 2 * w + px, (y1 + y2) / 2 * h + py
                for level, s in enumerate(STRIDES):
                    f = maps[level]
                    self.features[level].append(f[:, min(int(cy // s), f.shape[1] - 1), min(int(cx // s), f.shape[2] - 1)].float().cpu())
                self.labels.append(c)
                count[c] = count.get(c, 0) + 1

    def samplers(self):
        """per level: n -> (features, classes), Dirichlet mixtures of the rays of a class scaled by a sampled norm"""
        labels = torch.tensor(self.labels)
        classes = labels.unique()
        logging.info(f'cone replay: {len(classes)} old classes, fitted on {len(labels)} stored features per level')
        return [self._sampler(torch.stack(f), labels, classes) for f in self.features]

    def _sampler(self, features, labels, classes):
        g, rays, norms = torch.Generator().manual_seed(0), [], []
        for c in classes:
            x = features[labels == c]
            x = x if len(x) > 1 else x.repeat(2, 1)
            rays.append(spherical_rays(F.normalize(x, dim=1), self.k, g))
            norms.append([x.norm(dim=1).mean(), x.norm(dim=1).std()])
        rays, norms, dirichlet = torch.stack(rays), torch.tensor(norms), torch.distributions.Dirichlet(torch.full((self.k,), .5))

        def sample(n):
            c = torch.randint(0, len(classes), (n,), generator=g)
            z = F.normalize(torch.einsum('nk,nkd->nd', dirichlet.sample((n,)), rays[c]), dim=1)
            return z * (norms[c, 0] + norms[c, 1] * torch.randn(n, generator=g)).clamp(min=1e-3)[:, None], classes[c]
        return sample


def _flat(layer):
    w = layer.weight.detach().flatten(1)
    return w.clone() if layer.bias is None else torch.cat([w, layer.bias.detach()[:, None]], 1)


def _frozen(bn):
    return lambda x: F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, False, 0., bn.eps)


def protected_trainer(directions, samplers, n_samples, replay_weight):
    """an ultralytics trainer class; `directions` and `samplers` may be empty"""

    class ProtectedTrainer(DetectionTrainer):
        def _setup_train(self, *args, **kwargs):
            super()._setup_train(*args, **kwargs)
            layers = dict(self.model.named_modules())
            self.parts = [(layers[n], U.to(DEVICE)) for n, U in directions.items()]
            if self.parts:
                for m in self.model.modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        m.requires_grad_(False)
                        m.forward = _frozen(m)

        def _replay(self):
            loss = 0.
            for sample, branch in zip(samplers, self.model.model[-1].cv3):
                z, c = sample(n_samples // len(samplers))
                logits = branch[-1](z.to(DEVICE)[:, :, None, None])[:, :, 0, 0].float()
                loss = loss + F.binary_cross_entropy_with_logits(logits, F.one_hot(c, logits.shape[1]).float().to(DEVICE), reduction='sum') / len(z)
            (replay_weight * loss).backward()

        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            if samplers:
                self._replay()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.)
            old = [_flat(layer) for layer, _ in self.parts]
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            with torch.no_grad():
                for (layer, U), w0 in zip(self.parts, old):
                    d = _flat(layer) - w0
                    w, n = w0 + d - (d @ U) @ U.T, layer.weight[0].numel()
                    layer.weight.copy_(w[:, :n].reshape(layer.weight.shape))
                    if layer.bias is not None:
                        layer.bias.copy_(w[:, -1])
            if self.ema:
                self.ema.update(self.model)
    return ProtectedTrainer
