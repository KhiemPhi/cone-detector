"""Cone-native continual detector: one YOLO26, nothing frozen, no stored images or features.

Detector   the box head learns one class, "object" (labels of the task and confident boxes of the previous detector).
Cones      box feature = mean and maximum of a 7 x 7 RoIAlign of the layers LAYERS, concatenated. Per class: mean, count, up to K rays; one pooled scatter.
Training   cone loss   a box feature (centred, scaled, unit length) must be closer in angle to the rays of its class than to those of every
                       other class, by a margin. Rays of new classes are trained with the network. Rays of old classes are the stored
                       ones, carried by the current maps; samples of the old cones are classified as well.
           movement    the previous detector sees the same images. Per layer a linear map old -> new and one back are trained with the
                       detector and their errors are part of the loss: features may change, in a way the cones can follow.
After a task the map is fitted in closed form (previous -> new detector, boxes and random regions of the task's images) and applied to
all statistics: mean, ray -> A x + b; scatter -> A' S A. Then the classes of the task are written from the new features.
Made images (made_per_class > 0): before a task, images are optimised until the previous detector gives the strongest rays of each
           old class as box features (batch-norm statistics as a prior). Nothing is stored: they are made again from the cones each
           task. They stand in for old images: in training (movement and cone loss with the old class as label) and in the map fit.
Views (view_weight > 0): identity without labels. The batch is seen a second time, mirrored, at half size and with other colours; the
           feature of every box (labelled or not) must match its own second view and differ from every other box of the batch.
Test       boxes of the detector, named by the cones (top 3 classes, score = box score x class probability), as for the crop classifier.
"""
import copy
import logging
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

from yolo import cone_head
from yolo import distill
from yolo.crop_memory import name_boxes, weighted_rays
from yolo.data import write_dataset
from yolo.detector import letterbox, predict, train_detector
from yolo.evaluation import box_iou, score
from yolo.learners import Plain, finished

LAYERS, K = (4, 6, 8), 8      # not the SPPF layer 9: its cones could not be moved (CORe50: classes of task 1 fell to 12 % after three moves)
POINTS, SAMPLES, SCALE, MARGIN = 1024, 256, 20., .1
REBUILD_PARTS = (64, 64, 128)
SLOW_LAYERS = 11                # the backbone of YOLO26: layers 0 to 10


class ConeMemory:
    def __init__(self, k=K):
        self.k, self.means, self.counts, self.rays, self.weights, self.scatter = k, {}, {}, {}, {}, 0.
        self.far = {}                                             # class -> how far its own held-out boxes are from its mean (see known)

    def write(self, features, labels):
        x = features.double()
        for c in np.unique(labels).tolist():
            z = x[torch.from_numpy(labels == c)]
            mean, n = z.mean(0), len(z)
            rays, weight = weighted_rays(z.numpy(), np.ones(n), self.k)
            self.scatter = self.scatter + (z - mean).T @ (z - mean)
            if c in self.means:
                m0, n0 = self.means[c], self.counts[c]
                self.scatter += n0 * n / (n0 + n) * torch.outer(mean - m0, mean - m0)
                mean, n = (n0 * m0 + n * mean) / (n0 + n), n0 + n
                rays, weight = weighted_rays(np.r_[self.rays[c], rays], np.r_[self.weights[c], weight], self.k)
            self.means[c], self.counts[c], self.rays[c], self.weights[c] = mean, n, rays, weight

    def move(self, A, b):
        """x -> x A + b for everything stored"""
        self.means = {c: m @ A + b for c, m in self.means.items()}
        self.rays = {c: r @ A.numpy() + b.numpy() for c, r in self.rays.items()}
        self.scatter = A.T @ self.scatter @ A

    def spread(self):
        """per-channel within-class deviation, floored"""
        s = (self.scatter.diagonal() / sum(self.counts.values())).clamp(min=0).sqrt()
        return s.clamp(min=.05 * float(s.median()) + 1e-9)

    def probabilities(self, features, classes):
        """{readout: (n, classes)}: shrunk LDA on the means, on the nearest ray, and both"""
        s = self.spread()
        S = self.scatter / sum(self.counts.values()) / s[:, None] / s
        P = torch.linalg.inv(.7 * S + .3 * torch.eye(len(S), dtype=S.dtype))
        means = torch.stack([self.means[c] for c in classes]) / s
        rays = [torch.from_numpy(self.rays[c]) / s for c in classes]
        z = lambda v: (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True, correction=0) + 1e-9)
        out = dict(mean=[], cones=[], fused=[])
        for q in features.split(20000):
            q = q.double() / s
            d = lambda m: q @ (m @ P).T - .5 * ((m @ P) * m).sum(1)
            mean, cones = d(means), torch.stack([d(r).max(1).values for r in rays], 1)
            for k, v in (('mean', mean), ('cones', cones), ('fused', z(mean) + z(cones))):
                out[k].append(torch.softmax(v, 1).numpy())
        return {k: np.concatenate(v) if v else np.zeros((0, len(classes))) for k, v in out.items()}


def metric(memory):
    """spread, the metric P of the readout, and e0 = trace(P S): the expected squared distance of a box to the mean of its own class"""
    s = memory.spread()
    S = memory.scatter / sum(memory.counts.values()) / s[:, None] / s
    P = torch.linalg.inv(.7 * S + .3 * torch.eye(len(S), dtype=S.dtype))
    return s, P, float((P * S).sum())


def far(memory, features, labels):
    """{class: median squared distance of its boxes to its mean, as a multiple of e0}; measured on held-out boxes when a class is written"""
    s, P, e0 = metric(memory)
    out = {}
    for c in np.unique(labels).tolist():
        if c in memory.means:
            z = (features[torch.from_numpy(labels == c)].double() - memory.means[c]) / s
            out[c] = float(((z @ P) * z).sum(1).median()) / e0
    return out


def known(memory, features, classes, temperature, ratios=None):
    """"None of these": in (0, 1], small for a box that is far from every stored class. d2 is the squared distance to the nearest class
    mean in the metric of the readout; the reference is what d2 was for held-out boxes of that class when it was written
    (memory.far, a multiple of e0; 1 if not stored): exp(-max(0, d2 - reference) / (2 T reference)). Uses the cone memory only."""
    s, P, e0 = metric(memory)
    ratios = memory.__dict__.get('far', {}) if ratios is None else ratios
    middle = float(np.median(list(ratios.values()))) if ratios else 1.
    means, out = torch.stack([memory.means[c] for c in classes]) / s, []
    ref = e0 * torch.tensor([ratios.get(c, middle) for c in classes], dtype=torch.double)
    for q in features.split(20000):
        q = q.double() / s
        d2, near = (((q @ P) * q).sum(1)[:, None] - 2 * (q @ (means @ P).T - .5 * ((means @ P) * means).sum(1))).min(1)
        out.append(torch.exp(-(d2 - ref[near]).clamp(min=0) / (2 * temperature * ref[near])).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def smaller_share(a, b):
    """(n, m) intersection of the boxes a and b as a share of the smaller of the two"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(2)
    size = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return i / np.maximum(np.minimum(size(a)[:, None], size(b)[None]), 1e-12)


class Boxes(torch.utils.data.Dataset):
    """(image path, (n, 4) relative boxes) -> letterboxed image, boxes in its pixels"""

    def __init__(self, items, size):
        self.items, self.size = items, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        x, (w, h, px, py) = letterbox(self.items[i][0], self.size)
        b = torch.as_tensor(np.asarray(self.items[i][1], np.float32)).reshape(-1, 4)
        return x, b * torch.tensor([w, h, w, h]) + torch.tensor([px, py, px, py])


@torch.no_grad()
def box_features(nets, items, size, workers=6):
    """per network the (boxes, D) features of all boxes, in order"""
    store, out, hooks = {}, [[] for _ in nets], []
    taps = [cone_head.Tap(net) if cone_head.has_head(net) else None for net in nets]
    for n, net in enumerate(nets):
        hooks += [net.model[i].register_forward_hook(lambda _, a, o, n=n, i=i: store.__setitem__((n, i), o)) for i in LAYERS]
    for x, b in torch.utils.data.DataLoader(Boxes(items, size), 1, num_workers=workers, collate_fn=lambda v: v[0]):
        if not len(b):
            continue
        x, b = x[None].cuda(), b.cuda()
        for n, net in enumerate(nets):
            net(x)
            if taps[n]:
                f = cone_head.read_boxes(taps[n], torch.cat([torch.zeros(len(b), 1, device='cuda'), b.float()], 1))
                if cone_head.reads_both(net):
                    f = torch.cat([f] + [pooled(store[n, i], [b], store[n, i].shape[3] / x.shape[3]) for i in LAYERS], 1)
                out[n].append(f.cpu())
                continue
            out[n].append(torch.cat([pooled(store[n, i], [b], store[n, i].shape[3] / x.shape[3]) for i in LAYERS], 1).cpu())
    [h.remove() for h in hooks], [t.close() for t in taps if t]
    return [torch.cat(v) if v else torch.zeros(0, 0) for v in out]


def pooled(maps, boxes, scale):
    """[mean | max] over a 7 x 7 RoIAlign"""
    r = torchvision.ops.roi_align(maps.float(), boxes, 7, scale, 2, True)
    return torch.cat([r.mean((2, 3)), r.amax((2, 3))], 1)


def linear(u, v, weight=None):
    """ridge map u -> v (x -> x A + b) on standardised channels; weight: one per row"""
    q = (torch.ones(len(u), dtype=u.dtype) if weight is None else weight.to(u.dtype))[:, None]
    q = q / q.sum()
    mu, mv = (q * u).sum(0), (q * v).sum(0)
    s = (q * (u - mu) ** 2).sum(0).sqrt().clamp(min=1e-6)
    a = (u - mu) / s
    W = torch.linalg.solve((q * a).T @ a + .01 * torch.eye(u.shape[1], dtype=u.dtype), (q * a).T @ (v - mv))
    A = W / s[:, None]
    return A, mv - mu @ A


def fitted(u, v, weight, way):
    """way ('ridge', strength): one ridge map;  ('gain', strength): gain and offset per channel, plus a ridge map of what they leave over"""
    kind, lam = way
    q = (torch.ones(len(u), dtype=u.dtype) if weight is None else weight.to(u.dtype))[:, None]
    q = q / q.sum()
    mu, mv = (q * u).sum(0), (q * v).sum(0)
    var = (q * (u - mu) ** 2).sum(0)
    A0, b0 = torch.zeros(u.shape[1], u.shape[1], dtype=u.dtype), torch.zeros(u.shape[1], dtype=u.dtype)
    if kind == 'gain':
        g = ((q * (u - mu) * (v - mv)).sum(0) / var.clamp(min=1e-9)).clamp(.25, 4.)
        A0, b0 = torch.diag(g), mv - mu * g
    r = v - (u @ A0 + b0)
    mr, s = (q * r).sum(0), var.sqrt().clamp(min=1e-6)
    a = (u - mu) / s
    A = torch.linalg.solve((q * a).T @ a + lam * torch.eye(u.shape[1], dtype=u.dtype), (q * a).T @ (r - mr)) / s[:, None]
    return A0 + A, b0 + mr - mu @ A


WAYS = [('ridge', .01), ('ridge', .1), ('gain', .1), ('gain', 1.), ('gain', 10.)]


def chosen_map(u, v, weight, groups):
    """The map whose way of fitting carries the made images of old classes best: rows with group 0 or 1 (the made images, in two halves)
    are left out of the fit in turn and the error on them decides; rows with group -1 (real images of the task) are always in the fit.
    The map has to be right where the old cones are, and the made images are the only data there."""
    err = []
    for way in WAYS:
        e = 0.
        for g in (0, 1):
            fit, out = groups != g, groups == g
            A, b = fitted(u[fit], v[fit], weight[fit], way)
            e += float((((u[out] @ A + b - v[out]) ** 2).mean(0) / v[out].var(0).clamp(min=1e-12)).mean()) / 2
        err.append(e)
    way = WAYS[int(np.argmin(err))]
    return fitted(u, v, weight, way), way, err


MADE_SIZE, MADE_BOX = 384, (.2, .2, .8, .8)


def tensor_features(net, x, boxes, grad=False):
    """x (n, 3, h, w), boxes (n, k, 4) in pixels -> (n k, D)"""
    store = {}
    hooks = [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]
    tap = cone_head.Tap(net) if cone_head.has_head(net) else None
    with torch.set_grad_enabled(grad):
        net(x)
        rois = torch.cat([torch.arange(len(x), device=x.device).repeat_interleave(boxes.shape[1])[:, None].float(), boxes.flatten(0, 1)], 1)
        parts = [cone_head.read_boxes(tap, rois.float())] if tap else []
        if not tap or cone_head.reads_both(net):
            parts += [pooled(store[i], rois, store[i].shape[3] / x.shape[3]) for i in LAYERS]
        f = torch.cat(parts, 1)
    [h.remove() for h in hooks], tap and tap.close()
    return f


def make_images(net, memory, per_class, steps):
    """images whose central box has the strongest rays of each class as features under `net`: (n, 3, S, S) uint8 on the cpu, classes (n,)"""
    targets, classes = [], []
    for c in sorted(memory.means):
        k = np.argsort(-memory.weights[c])[:per_class]
        targets.append(torch.from_numpy(memory.rays[c][k]))
        classes += [c] * len(k)
    targets, s, stats = torch.cat(targets).float().cuda(), memory.spread().float().cuda(), []
    hooks = [m.register_forward_hook(lambda m, a, o: stats.append((a[0].float().mean((0, 2, 3)) - m.running_mean).norm() + (a[0].float().var((0, 2, 3)) - m.running_var).norm()) if a[0].requires_grad else None)
             for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    box, out, fits = torch.tensor(MADE_BOX, device='cuda') * MADE_SIZE, [], []
    torch.cuda.empty_cache()
    for t in targets.split(32):
        w = torch.zeros(len(t), 3, MADE_SIZE, MADE_SIZE, device='cuda').normal_(0, .5).requires_grad_(True)
        opt = torch.optim.Adam([w], .05)
        for _ in range(steps):
            stats.clear()
            dx, dy = np.random.randint(-16, 17, 2).tolist()
            x = torch.roll(torch.sigmoid(w), (dy, dx), (2, 3))
            f = tensor_features(net, x, (box + torch.tensor([dx, dy, dx, dy], device='cuda'))[None, None].expand(len(x), 1, 4), True)
            fit = ((f - t) / s).pow(2).mean()
            tv = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
            loss = fit + .05 * torch.stack(stats).mean() + .5 * tv
            opt.zero_grad(), loss.backward(), opt.step()
        out.append((torch.sigmoid(w.detach()) * 255).round().byte().cpu())
        fits.append(float(F.cosine_similarity(f.detach() / s, t / s).mean()))
    [h.remove() for h in hooks]
    stats.clear()
    logging.info(f'{len(targets)} images made from the cones of {len(memory.means)} classes; cosine of their features to the rays {np.mean(fits):.3f}')
    return torch.cat(out), torch.tensor(classes)


class ConeLoss:
    """the detection loss on class-agnostic labels plus the cone and movement terms; called by the model after its forward pass"""

    def __init__(self, model, base, previous, memory, n_classes, args, made=None):
        self.base, self.nc, self.args, self.new, self.old, self.log, self.ready = base, n_classes, args, {}, {}, [], False
        self.model, self.made = model, made
        self.memory = memory if memory is not None and memory.means else None
        self.taught = args.get('_distill')                        # the tables of the teacher experiment (yolo/distill.py), or None
        self.teacher = YOLO(previous).model.float().cuda().eval().requires_grad_(False) if previous and (args['move_weight'] or made is not None) else None
        self.first, self.start = {}, None
        self.tap = cone_head.Tap(model) if cone_head.has_head(model) else None      # the cones live on the features of this head (yolo/cone_head.py)
        self.old_tap = cone_head.Tap(self.teacher) if self.tap and self.teacher else None
        if args['anchor_weight']:                                 # the backbone before any detector training: what it saw must stay readable
            self.start = DetectionModel(re.sub(r'(-cls)?\.pt$', '.yaml', os.path.basename(args['init'])), nc=1, verbose=False)
            self.start.load(torch.load(args['init'], map_location='cpu', weights_only=False))
            if args['ssl_init']:
                self.start.load_state_dict({k: v for k, v in torch.load(args['ssl_init'], map_location='cpu')['model'].items() if int(k.split('.')[1]) <= LAYERS[-1]}, strict=False)
            self.start = self.start.float().cuda().eval().requires_grad_(False)
            for i in LAYERS:
                self.start.model[i].register_forward_hook(lambda _, a, o, i=i: self.first.__setitem__(i, o))
        for i in LAYERS:
            model.model[i].register_forward_hook(lambda _, a, o, i=i: self.new.__setitem__(i, o))
            if self.teacher:
                self.teacher.model[i].register_forward_hook(lambda _, a, o, i=i: self.old.__setitem__(i, o))

    def update(self):
        self.base.update()

    def build(self):
        self.dims = [self.new[i].shape[1] for i in LAYERS]
        self.both = self.tap is not None and cone_head.reads_both(self.model)
        head, box = [cone_head.DIM] if self.tap else [], [d for d in self.dims for _ in range(2)] if not self.tap or self.both else []
        D = sum(head) + sum(box)
        self.slices = [slice(0, sum(head))] * bool(head) + [slice(sum(head), D)] * bool(box)   # each has its own cone loss
        self.rays = torch.nn.Parameter(.01 * torch.randn(self.nc, K, D, device='cuda'))
        self.seen, self.center, self.scale = torch.zeros(self.nc, dtype=torch.bool, device='cuda'), None, None
        self.project = torch.nn.Linear(D, 128).cuda()
        params = [self.rays] + list(self.project.parameters())
        self.rebuilding = bool(self.args['rebuild_weight']) and not (self.teacher and self.args['rebuild_first'])
        if self.rebuilding:                                       # a side task: every cell of a box is a sparse positive mix of a few shared directions
            self.part_rays = [torch.nn.Parameter(.1 * torch.randn(p, d, device='cuda')) for p, d in zip(REBUILD_PARTS, self.dims)]
            self.part_thr = [torch.nn.Parameter(torch.full((p,), .1, device='cuda')) for p in REBUILD_PARTS]
            self.part_frame = [None] * len(self.dims)
            params += self.part_rays + self.part_thr
        if self.start is not None:
            self.readers = [torch.nn.Linear(d, d).cuda() for d in self.dims]
            for m in self.readers:
                torch.nn.init.eye_(m.weight), torch.nn.init.zeros_(m.bias)
                params += list(m.parameters())
        if self.taught is not None:
            self.head = distill.load_head(self.taught['previous_head'], self.dims, self.taught['targets'].shape[1], self.args['context'])
            params += list(self.head.parameters())
        if self.teacher:
            self.maps, self.back = ([torch.nn.Linear(d, d).cuda() for d in self.dims] if not self.tap or self.both else [] for _ in range(2))
            self.head_maps = [torch.nn.Linear(cone_head.DIM, cone_head.DIM).cuda() for _ in range(2)] if self.tap else []   # old -> new, new -> old
            for m in self.maps + self.back + self.head_maps:
                torch.nn.init.eye_(m.weight), torch.nn.init.zeros_(m.bias)
                params += list(m.parameters())
        if self.memory:
            m = self.memory
            self.q = sorted(m.means)
            self.qt = torch.tensor(self.q, device='cuda')
            self.old_points = torch.stack([torch.from_numpy(m.rays[c])[torch.arange(K) % len(m.rays[c])] for c in self.q]).float().cuda()
            self.old_weights = [m.weights[c] / m.weights[c].sum() for c in self.q]
            val, vec = torch.linalg.eigh(m.scatter / sum(m.counts.values()))
            self.root = (vec * val.clamp(min=0).sqrt()).T.float().cuda()
            self.seen[self.qt] = True
        self.optimizer, self.ready = torch.optim.AdamW(params, 1e-3, weight_decay=0.), True

    def rebuild(self, rois, width):
        out = 0.
        for i, l in enumerate(LAYERS):
            g = torchvision.ops.roi_align(self.new[l].float(), rois, 7, self.new[l].shape[3] / width, 2, True)
            x = g.permute(0, 2, 3, 1).reshape(-1, g.shape[1])
            x = x[torch.randint(len(x), (4096,), device='cuda')]
            with torch.no_grad():
                centre, scale = x.mean(0), x.std(0).clamp(min=1e-4) * x.shape[1] ** .5
                if self.part_frame[i] is None:
                    self.part_frame[i] = [centre, scale]
                    self.part_rays[i].copy_(((x - centre) / scale)[torch.randint(len(x), (len(self.part_rays[i]),), device='cuda')])
                self.part_frame[i] = [.99 * self.part_frame[i][0] + .01 * centre, .99 * self.part_frame[i][1] + .01 * scale]
            z = (x - self.part_frame[i][0]) / self.part_frame[i][1]
            R = F.normalize(self.part_rays[i], dim=1)
            a = F.relu(F.normalize(z, dim=1) @ R.T - self.part_thr[i]) * z.norm(dim=1, keepdim=True)
            out = out + ((a @ R - z).pow(2).sum(1).mean() / z.pow(2).sum(1).mean().clamp(min=1e-6) + self.args['sparse'] * a.sum(1).mean() / z.norm(dim=1).mean().clamp(min=1e-6)) / len(LAYERS)
        return out

    def averages(self, rois, width):
        return torch.cat([pooled(self.new[i], rois, self.new[i].shape[3] / width) for i in LAYERS], 1)

    def carried(self, x):
        """features of the previous detector -> where the current maps put them"""
        if self.tap:
            h, x = self.head_maps[0](x[:, :cone_head.DIM]), x[:, cone_head.DIM:]
            if not self.both:
                return h
            return torch.cat([h] + [m(v) for m, v in zip([m for m in self.maps for _ in range(2)], x.split([d for d in self.dims for _ in range(2)], 1))], 1)
        return torch.cat([m(v) for m, v in zip([m for m in self.maps for _ in range(2)], x.split([d for d in self.dims for _ in range(2)], 1))], 1)

    def cones(self, fresh, y):
        z, q = fresh[:0], []
        with torch.no_grad():
            if self.memory:
                q = np.random.randint(len(self.q), size=SAMPLES)
                at = [np.random.choice(len(self.old_weights[v]), p=self.old_weights[v]) % K for v in q]
                z = self.carried(self.old_points[torch.from_numpy(q).cuda(), torch.tensor(at, device='cuda')] + torch.randn(SAMPLES, len(self.root), device='cuda') @ self.root)
                points = self.carried(self.old_points.flatten(0, 1)).view(len(self.q), K, -1)
            both = torch.cat([fresh.detach(), z])
            center, scale = (fresh.detach().mean(0) + z.mean(0)) / 2 if len(z) else fresh.detach().mean(0), both.std(0)
            if self.center is None:
                self.center, self.scale = center, scale
            self.center, self.scale = .99 * self.center + .01 * center, .99 * self.scale + .01 * scale
            self.seen[y] = True
        t = torch.cat([y, self.qt[torch.from_numpy(q).cuda()]]) if len(z) else y
        x, loss = torch.cat([fresh, z]), 0.
        for part in self.slices:
            floor = .05 * float(self.scale[part].median()) + 1e-6
            unit = lambda v: F.normalize((v[..., part] - self.center[part]) / self.scale[part].clamp(min=floor), dim=-1)
            R = F.normalize(self.rays[..., part], dim=2)
            if self.memory:
                R = R.index_copy(0, self.qt, unit(points))
            cos = torch.einsum('nd,ckd->nck', unit(x), R)
            v = (torch.softmax(10 * cos, 2) * cos).sum(2) - MARGIN * F.one_hot(t, self.nc)
            loss = loss + F.cross_entropy((SCALE * v).masked_fill(~self.seen, -1e4), t)
        return loss

    def __call__(self, preds, batch):
        t = self.taught
        if t is not None:                                          # labels are box numbers: class and teacher feature by table; hands are no objects
            raw = batch['cls'].view(-1).long().cuda()
            keep = (t['inst_class'][raw] <= self.nc).to(batch['cls'].device)
            hand_b, hand_j = batch['bboxes'][~keep].cuda().float(), batch['batch_idx'][~keep].cuda().long().view(-1)
            batch, inst = dict(batch, cls=batch['cls'][keep], bboxes=batch['bboxes'][keep], batch_idx=batch['batch_idx'][keep]), raw[keep.cuda()]
        loss, items = self.base(preds, dict(batch, cls=torch.zeros_like(batch['cls'])))
        if not torch.is_grad_enabled():
            return loss, items
        img = batch['img']
        if self.teacher:
            with torch.no_grad():
                self.teacher(img)
        if self.start is not None:
            with torch.no_grad():
                x = img.float()
                for m in self.start.model[:LAYERS[-1] + 1]:
                    x = m(x)
        if not self.ready:
            self.build()
        now, was = self.tap and self.tap.features(), None
        if self.old_tap:
            with torch.no_grad():
                was = self.old_tap.features()
        zero = torch.zeros((), device='cuda')
        forth = back = cone = rebuilt = anchor = taught = zero
        with torch.autocast('cuda', enabled=False):
            b, j, cls = batch['bboxes'].cuda().float(), batch['batch_idx'].cuda().long().view(-1), batch['cls'].cuda().long().view(-1)
            if t is not None:
                cls = t['inst_class'][inst]
            def movement(p, at, share):
                nonlocal forth, back
                p = p.clamp(0, .9999)
                for i, forward, backward in zip(LAYERS, self.maps, self.back):
                    h, w = self.new[i].shape[2:]
                    r, c = (p[:, 1] * h).long(), (p[:, 0] * w).long()
                    n, o = self.new[i][at, :, r, c].float(), self.old[i][at, :, r, c].float()
                    forth = forth + share * ((forward(o) - n).pow(2).mean(0) / n.detach().var(0).clamp(min=1e-4)).mean() / len(LAYERS)
                    back = back + share * ((backward(n) - o).pow(2).mean(0) / o.var(0).clamp(min=1e-4)).mean() / len(LAYERS)

            def head_movement(now, was, rois, share):
                """the same for the cone head: at the points that predict the boxes, and as many points anywhere"""
                nonlocal forth, back
                img_, at_ = torch.randint(len(now), (POINTS,), device='cuda'), torch.randint(now.shape[1], (POINTS,), device='cuda')
                if len(rois):
                    q = torch.randint(len(rois), (POINTS,), device='cuda')
                    best = cone_head.points_of(rois, *self.tap.predictions())[0]
                    img_, at_ = torch.cat([rois[q, 0].long(), img_]), torch.cat([best[q, torch.randint(best.shape[1], (POINTS,), device='cuda')], at_])
                n, o = now[img_, at_], was[img_, at_]
                level = lambda v: v.var(0).clamp(min=.05 * float(v.var(0).mean()) + 1e-6)   # a channel that hardly varies must not dominate
                forth = forth + self.args['head_hold'] * share * ((self.head_maps[0](o) - n).pow(2).mean(0) / level(n.detach())).mean()
                back = back + self.args['head_hold'] * share * ((self.head_maps[1](n) - o).pow(2).mean(0) / level(o)).mean()

            if self.start is not None:                                # a linear reader of the present features gives back those of the start
                p, at = torch.rand(2 * POINTS, 2, device='cuda').clamp(0, .9999), torch.randint(len(img), (2 * POINTS,), device='cuda')
                if len(b):
                    k = torch.randint(len(b), (POINTS,), device='cuda')
                    p[:POINTS], at[:POINTS] = (b[k, :2] + (torch.rand(POINTS, 2, device='cuda') - .5) * b[k, 2:]).clamp(0, .9999), j[k]
                for i, reader in zip(LAYERS, self.readers):
                    h, w = self.new[i].shape[2:]
                    r, c = (p[:, 1] * h).long(), (p[:, 0] * w).long()
                    n, o = self.new[i][at, :, r, c].float(), self.first[i][at, :, r, c].float()
                    anchor = anchor + ((reader(n) - o).pow(2).mean(0) / o.var(0).clamp(min=1e-4)).mean() / len(LAYERS)
            if self.old_tap:
                head_movement(now, was, torch.cat([j[:, None].float(), torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) * img.shape[3]], 1), 1.)
            if self.teacher and (not self.tap or self.both):
                p, at = torch.rand(POINTS, 2, device='cuda'), torch.randint(len(img), (POINTS,), device='cuda')
                if len(b):                                            # half of the points inside boxes
                    k = torch.randint(len(b), (POINTS,), device='cuda')
                    p, at = torch.cat([b[k, :2] + (torch.rand(POINTS, 2, device='cuda') - .5) * b[k, 2:], p]), torch.cat([j[k], at])
                movement(p, at, 1.)
            first = None
            if self.args['view_weight'] and len(b) > 3 and self.center is not None:
                kv = torch.randperm(len(b), device='cuda')[:SAMPLES]
                bv, jv = torch.cat([b[kv, :2] - b[kv, 2:] / 2, b[kv, :2] + b[kv, 2:] / 2], 1), j[kv]
                first = torch.cat([pooled(self.new[i], torch.cat([jv[:, None].float(), bv * img.shape[3]], 1), self.new[i].shape[3] / img.shape[3]) for i in LAYERS], 1)
            k = (cls < self.nc).nonzero()[:, 0]                       # boxes with a class; pseudo-labels have none
            fresh, y = None, cls[:0]
            if len(k) > 1:
                k = k[torch.randperm(len(k), device='cuda')[:4 * SAMPLES if self.tap else SAMPLES]]
                xy = torch.cat([b[k, :2] - b[k, 2:] / 2, b[k, :2] + b[k, 2:] / 2], 1) * img.shape[3]
                if self.tap:                                          # each box as it will be read, and at one of its points alone
                    rois = torch.cat([j[k, None].float(), xy], 1)
                    at, w = cone_head.points_of(rois, *self.tap.predictions(), 2 * cone_head.BEST)
                    best = w[:, :cone_head.BEST]
                    one = torch.multinomial((w > 0).float(), 1)
                    fresh = torch.cat([cone_head.read(now, rois, at[:, :cone_head.BEST], best / best.sum(1, keepdim=True)), cone_head.read(now, rois, at.gather(1, one), torch.ones_like(one, dtype=torch.float))])
                    if self.both:
                        fresh = torch.cat([fresh, self.averages(rois, img.shape[3]).repeat(2, 1)], 1)
                    y = cls[k].repeat(2)
                else:
                    fresh, y = torch.cat([pooled(self.new[i], torch.cat([j[k, None].float(), xy], 1), self.new[i].shape[3] / img.shape[3]) for i in LAYERS], 1), cls[k]
                if self.rebuilding:
                    rebuilt = self.rebuild(torch.cat([j[k, None].float(), xy], 1), img.shape[3])
                if t is not None:                                     # the head's feature of a box = the teacher's feature of its crop
                    z, kind = self.head(self.new[LAYERS[-1]], fresh, torch.cat([j[k, None].float(), xy], 1), img.shape[2:])
                    z, goal = F.normalize(z.float(), dim=1), t['targets'][inst[k]]
                    own = (z * goal).sum(1)
                    taught = 1 - own.mean() + 10 * F.mse_loss(z @ z.T, goal @ goal.T)
                    if self.args['apart_weight'] and len(z) > 3:      # a stream shows one object at a time: the same answer for every box would do.
                        zc, gc = F.normalize(z - z.mean(0), dim=1), F.normalize(goal - goal.mean(0), dim=1)   # So also: what sets a box apart from the others of the batch
                        taught = taught + self.args['apart_weight'] * (1 - (zc * gc).sum(1).mean())
                    if len(t['rays']):                                # and closer to it than to the cones of every other class
                        other = t['ray_class'][None] != y[:, None]
                        logits = torch.cat([own[:, None], (z @ t['rays'].T).masked_fill(~other, -1e4)], 1) / .1
                        taught = taught + self.args['alike_weight'] * F.cross_entropy(logits, torch.zeros(len(z), dtype=torch.long, device='cuda'))
                    if kind is not None:
                        known_hands = torch.tensor([os.path.basename(f) in t['hands'] for f in batch['im_file']], device='cuda')
                        cells = distill.cell_kinds(kind.shape[2:], j, b, hand_j, hand_b, known_hands, len(img))
                        if (cells >= 0).any():
                            taught = taught + self.args['kind_weight'] * F.cross_entropy(kind.float(), cells, ignore_index=distill.UNSURE)
        if self.made is not None and self.teacher and fresh is not None:   # images made from the old cones: a second pass of both detectors
            n = self.args['made_batch']
            k = torch.randint(len(self.made[0]), (n,))
            dx, dy = np.random.randint(-32, 33, 2).tolist()
            x = torch.roll(self.made[0][k].cuda().float() / 255, (dy, dx), (2, 3))
            if np.random.rand() < .5:
                x, dx = x.flip(3), -dx
            with torch.no_grad():
                self.teacher(x)
            bn = [m for m in self.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
            for m in bn:                                              # running statistics, and no update of them by made images
                m.training = False
            self.model(x)
            now = self.tap and self.tap.features()
            for m in bn:
                m.training = True
            with torch.autocast('cuda', enabled=False):
                box = torch.tensor(MADE_BOX, device='cuda') * MADE_SIZE + torch.tensor([dx, dy, dx, dy], device='cuda')
                rois = torch.cat([torch.arange(n, device='cuda')[:, None].float(), box[None].expand(n, 4)], 1)
                if self.args['made_cone']:                            # the made images as examples of their old class in the cone loss
                    more = [cone_head.read(now, rois, *cone_head.points_of(rois, *self.tap.predictions()))] if self.tap else []
                    if not self.tap or self.both:
                        more.append(self.averages(rois, MADE_SIZE))
                    fresh = torch.cat([fresh, torch.cat(more, 1)])
                    y = torch.cat([y, self.made[1][k].cuda()])
                if self.old_tap:
                    with torch.no_grad():
                        was = self.old_tap.features()
                    head_movement(now, was, rois, self.args['made_weight'])
                if not self.tap or self.both:
                    at = torch.randint(n, (POINTS // 2,), device='cuda')
                    inside = (box[None, :2] + torch.rand(POINTS // 2, 2, device='cuda') * (box[2:] - box[:2])) / MADE_SIZE
                    movement(torch.where(torch.rand(POINTS // 2, 1, device='cuda') < .5, inside, torch.rand(POINTS // 2, 2, device='cuda')), at, self.args['made_weight'])
        view = zero
        if first is not None:                                         # the second view: mirrored, half size, other colours
            x = F.interpolate(img.float(), scale_factor=.5, mode='bilinear', align_corners=False).flip(3)
            x = (x * (.6 + .8 * torch.rand(len(x), 1, 1, 1, device='cuda')) * (.8 + .4 * torch.rand(len(x), 3, 1, 1, device='cuda'))).clamp(0, 1)
            bn = [m for m in self.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
            for m in bn:
                m.training = False
            self.model(x)
            for m in bn:
                m.training = True
            with torch.autocast('cuda', enabled=False):
                mirrored = torch.stack([1 - bv[:, 2], bv[:, 1], 1 - bv[:, 0], bv[:, 3]], 1) * x.shape[3]
                second = torch.cat([pooled(self.new[i], torch.cat([jv[:, None].float(), mirrored], 1), self.new[i].shape[3] / x.shape[3]) for i in LAYERS], 1)
                floor = .05 * float(self.scale.median()) + 1e-6
                code = lambda v: F.normalize(self.project((v - self.center) / self.scale.clamp(min=floor)), dim=1)
                logits, target = code(first) @ code(second).T / .1, torch.arange(len(first), device='cuda')
                view = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        with torch.autocast('cuda', enabled=False):
            if fresh is not None and self.args['cone_weight']:
                cone = self.cones(fresh, y)
            extra = self.args['move_weight'] * (forth + back) + self.args['cone_weight'] * cone + self.args['view_weight'] * view + self.args['rebuild_weight'] * rebuilt + self.args['anchor_weight'] * anchor + self.args['distill_weight'] * taught
        self.log.append([float(loss.sum()) / len(img), float(forth), float(back), float(cone), float(view) + float(rebuilt) + float(anchor) + float(taught)])
        return loss.sum() + extra * len(img), items


def frame_key(path):
    """the name of a frame without the task it was filed under"""
    return os.path.basename(path).split('__', 1)[-1]


def record_key(name):
    """order of recording: session, object, frame for CORe50 (..._C_<session>_<object>_<frame>.png); the name itself otherwise"""
    m = re.search(r'C_(\d+)_(\d+)_(\d+)\.', os.path.basename(name))
    return (0, *map(int, m.groups()), '') if m else (1, 0, 0, 0, os.path.basename(name))


def stream_plan(n, chunk, updates, buffer, seed):
    """Frames 0..n-1 arrive `chunk` at a time, in order; after each arrival `updates` steps are made.
    A step sees the frames that just arrived and as many drawn from a buffer of at most `buffer` earlier frames of the task (kept by
    reservoir sampling: every frame so far is in it with the same chance). Without a buffer the arrived frames are seen twice.
    Returns the steps [(new frames, buffer frames)] and the buffer at the end. Nothing that has not arrived is ever used."""
    rng, kept, steps = np.random.default_rng(seed), [], []
    for a in range(0, n, chunk):
        new = list(range(a, min(a + chunk, n)))
        for _ in range(updates):
            steps.append((new, [int(i) for i in rng.choice(kept, len(new))] if kept else []))
        for i in new:                                             # the arrived frames enter the buffer after their steps
            if len(kept) < buffer:
                kept.append(i)
            elif buffer and rng.random() < buffer / (i + 1):
                kept[rng.integers(buffer)] = i
    return steps, sorted(kept)


class Stream(torch.utils.data.Dataset):
    """the training set of ultralytics, read by the keys of StreamSampler: (image, the 3 other images of its mosaic or None)"""

    def __init__(self, base, hyp):
        self.base, self.plain = base, copy.copy(base)
        self.plain.close_mosaic(copy.copy(hyp))                   # the transforms ultralytics uses once mosaic is off
        self.mix = next(t for t in base.transforms.transforms if hasattr(t, 'get_indexes'))

    def __getattr__(self, k):
        return getattr(self.__dict__['base'], k)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        i, others = key
        if others is None:                                        # a frame that just arrived: as it is (flip, colour, scale)
            return self.plain[i]
        self.mix.get_indexes = lambda: list(others)            # a buffer frame: mosaic with other buffer frames
        return self.base[i]

    def close_mosaic(self, hyp):
        pass


class StreamSampler:
    def __init__(self, order, steps, epochs, seed):
        self.order, self.steps, self.n, self.seed = order, steps, len(steps) // epochs, seed

    def __len__(self):
        return self.n

    def __iter__(self):
        rng, o = np.random.default_rng(self.seed), self.order
        for new, old in self.steps:
            if old:
                yield [(o[i], None) for i in new] + [(o[i], [o[j] for j in rng.choice(old, 3)]) for i in old]
            else:
                yield [(o[i], None) for i in new + new]


def cone_trainer(previous, memory, n_classes, args, made=None):
    class Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = DetectionModel(cfg, nc=1, ch=self.data['channels'], verbose=False)
            if args['cone_head']:
                cone_head.attach(model, args['cone_head'] == 'both')                           # before loading: the head of the previous detector is taken over
            if weights:
                model.load(weights)
            if not previous and args['ssl_init']:                 # the backbone as the label-free stage left it (yolo/cone_ssl.py)
                state = {k: v for k, v in torch.load(args['ssl_init'], map_location='cpu')['model'].items() if int(k.split('.')[1]) <= LAYERS[-1]}
                missing = model.load_state_dict(state, strict=False)
                logging.info(f'backbone of the label-free stage loaded: {len(state)} tensors from {args["ssl_init"]}')
            return model

        def set_model_attributes(self):
            super().set_model_attributes()
            self.model.nc, self.model.names = 1, {0: 'object'}

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
            if mode != 'train' or not args['stream']:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            from ultralytics.data.build import InfiniteDataLoader, seed_worker
            base = self.build_dataset(dataset_path, mode, batch_size)
            order = sorted(range(len(base)), key=lambda i: record_key(base.im_files[i]))
            steps, _ = stream_plan(len(order), batch_size // 2, args['stream_updates'], args['stream_buffer'], args['current_seed'])
            self.args.close_mosaic = 0                            # the loader is never restarted: the stream goes on over the epochs
            logging.info(f'  stream: {len(order)} frames in the order of recording, {batch_size // 2} arrive at a time, {args["stream_updates"]} steps each, buffer {args["stream_buffer"]}: {len(steps)} steps')
            loader = InfiniteDataLoader(Stream(base, self.args), batch_sampler=StreamSampler(order, steps, self.epochs, args['current_seed']), num_workers=self.args.workers,
                                      prefetch_factor=2 if self.args.workers else None, pin_memory=torch.cuda.is_available(), collate_fn=base.collate_fn, worker_init_fn=seed_worker)
            object.__setattr__(loader, 'batch_size', batch_size)   # the trainer reads it; a loader with its own batches has none
            arrive = [(new[-1] + 1) / args['stream_fps'] for new, _ in steps]   # second of the recording at which a step's newest frame exists
            clock = [time.time()]
            self.add_callback('on_train_batch_end', lambda t: clock.append(time.time()))

            def report(t):
                # as if the camera were live: a step cannot start before its frames exist, and steps run one after another
                took, at, late = np.diff(clock)[:len(arrive)], 0., []
                for a, d in zip(arrive, took):
                    at = max(at, a) + d
                    late.append(at - a)
                steady = float(np.median(took))
                logging.info(f'  stream clock: {len(took)} steps in {took.sum():.0f} s ({1 / steady:.2f} steps/s, {2 * (batch_size // 2) / steady:.0f} images/s); '
                             f'recording lasts {len(order) / args["stream_fps"]:.0f} s at {args["stream_fps"]:g} kept frames/s; live, training would end {at - len(order) / args["stream_fps"]:.0f} s '
                             f'after the last frame; behind the camera by {np.median(late):.0f} s (median), {max(late):.0f} s (worst); busy {100 * took.sum() / at:.0f} % of the time')
            self.add_callback('on_train_end', report)
            return loader

        def _setup_train(self, *a, **k):
            super()._setup_train(*a, **k)
            self.cones = self.model.criterion = ConeLoss(self.model, self.model.init_criterion(), previous, memory, n_classes, args, made)
            if args.get('_distill') is not None:
                self.add_callback('on_train_end', lambda t: torch.save(t.cones.head.state_dict(), args['_distill']['head']) if t.cones.ready else None)
            self.add_callback('on_train_epoch_start', lambda t: setattr(t, '_oom_retries', 3))   # out of memory stops the run: ultralytics would halve the batch and go on
            self.add_callback('on_train_epoch_end', lambda t: (logging.info('  epoch %d: detection %.3f, old->new error %.3f, new->old error %.3f, cones %.3f, views %.3f' % (t.epoch + 1, *np.mean(t.cones.log, 0))), t.cones.log.clear()))

        def build_optimizer(self, model, *a, **k):
            """after the first task the backbone learns more slowly than the box head (nothing is frozen)"""
            opt = super().build_optimizer(model, *a, **k)
            if previous and args['slow'] != 1:
                m = model.module if hasattr(model, 'module') else model
                slow = {id(p) for layer in m.model[:SLOW_LAYERS] for p in layer.parameters()}
                for g in list(opt.param_groups):
                    mine = [p for p in g['params'] if id(p) in slow]
                    if mine:
                        g['params'] = [p for p in g['params'] if id(p) not in slow]
                        opt.add_param_group({**{k: v for k, v in g.items() if k != 'params'}, 'params': mine, 'lr': g['lr'] * args['slow']})
            return opt

        def validate(self):                                       # the labels have classes, the head has one: no validation
            return {}, 0.

        def final_eval(self):
            from ultralytics.utils.torch_utils import strip_optimizer
            for f in (self.last, self.best):
                if f.exists():
                    strip_optimizer(f)

        def optimizer_step(self):
            o = self.cones.optimizer
            self.scaler.unscale_(o)
            self.scaler.step(o)
            o.zero_grad()
            super().optimizer_step()
    return Trainer


class ConeNative(Plain):
    def __init__(self, args, data):
        super().__init__(args, data)
        self.memory, self.unknown = ConeMemory(), len(data.classes)
        for k, v in dict(cone_weight=1., move_weight=1., memory_images=2000, pseudo_label_threshold=.5, made_per_class=0, made_steps=200,
                          made_batch=16, made_weight=1., made_share=.3, made_cone=True, view_weight=0., joint_map=False, rebuild_weight=0., sparse=.02, rebuild_first=False, slow=1., ssl_init=None, anchor_weight=0., later_epochs=None, stream=False, stream_updates=6, stream_buffer=256, stream_fps=2., reject=(2.,), map_choice=False, distill=None, context=True, distill_weight=1., alike_weight=.5, kind_weight=.5, apart_weight=0., reader=0., hands=None, pseudo_overlap=1., cone_head=False, head_hold=1.).items():
            args.setdefault(k, v)
        if args['distill']:                                       # the teacher's feature of every labelled box; the hands of the frames
            self.table, self.hand_boxes = {frame_key(k): v for k, v in torch.load(args['distill']).items()}, {}
            for file in (f for f in os.listdir(args['hands'] or '.') if args['hands'] and f.startswith('index_')):
                for line in open(os.path.join(args['hands'], file)):
                    name, _, _, _, x, y = line.split()
                    self.hand_boxes[frame_key(name[:-4] + '.jpg')] = (os.path.join(args['hands'], name), int(x), int(y))

    def incremental_train(self):
        self.t += 1
        self.train_items, self.held_out = self.data.task_images(self.t)
        self.previous, name = self.weights, f'task{self.t + 1}'
        self.weights = os.path.abspath(os.path.join(self.args['log_dir'], 'runs', name, 'weights', 'last.pt'))
        state = os.path.join(self.args['log_dir'], f'memory_task{self.t + 1}.pt')
        if os.path.exists(self.weights) and finished(self.weights) and os.path.exists(state):
            logging.info(f'task {self.t + 1}: detector and cones found, training skipped')
            self.memory.__dict__.update(torch.load(state, weights_only=False))
        else:
            self.made, clock = None, time.time()
            if self.args['distill']:                              # the teacher has watched the task's frames: its cones of the new classes
                rows = [(self.table[frame_key(p)], [v[0] for v in b]) for p, b in self.train_items if b]
                self.memory.write(torch.cat([f for f, _ in rows]).double(), np.array(sum((c for _, c in rows), [])))
            if self.previous and self.memory.means and self.args['made_per_class']:
                torch.manual_seed(self.t)
                self.made = make_images(self.network(self.previous), self.memory, self.args['made_per_class'], self.args['made_steps'])
                logging.info(f'task {self.t + 1}: images of old classes made in {time.time() - clock:.0f} s')
            if not (os.path.exists(self.weights) and finished(self.weights)):
                clock = time.time()
                extra = self.pseudo_labels() if self.previous else {}
                logging.info(f'task {self.t + 1}: boxes of the previous detector found in {time.time() - clock:.0f} s')
                items, names = self.train_items, self.data.classes + ['object']
                if self.args['distill']:
                    items, extra, names = self.instances(extra)
                file = write_dataset(os.path.join(self.args['log_dir'], 'data', name), items, self.held_out, names, extra)
                short = dict(self.args, epochs=self.args['later_epochs']) if self.previous and self.args['later_epochs'] else self.args   # a detector that starts from the previous one needs fewer epochs
                start = time.time()
                train_detector(short, file, self.previous or self.args['init'], self.args['log_dir'], name,
                               cone_trainer(self.previous, self.memory, len(self.data.classes), self.args, self.made))
                self.args.pop('_distill', None)
                logging.info(f'task {self.t + 1}: detector trained in {time.time() - start:.0f} s')
            clock = time.time()
            self.remember()
            logging.info(f'task {self.t + 1}: cones moved and written in {time.time() - clock:.0f} s')
            torch.save(self.memory.__dict__, state)
        self.model = YOLO(self.weights)

    def head_file(self, weights):
        return os.path.join(os.path.dirname(weights), 'head.pt') if weights else None

    def head(self, net):
        return distill.load_head(self.head_file(self.weights), self.dims(net), len(next(iter(self.table.values()))[0]), self.args['context']).eval()

    def instances(self, extra):
        """the task's labels with the number of the box as its class, so that a box keeps its teacher feature through the
        augmentations; pseudo-labels and hands get two numbers of their own. Sets the tables the loss reads."""
        from PIL import Image
        nc, classes, targets, items, hands = len(self.data.classes), [], [], [], set()
        for path, boxes in self.train_items:
            f = self.table.get(frame_key(path), [])
            assert len(f) == len(boxes), path
            items.append((path, [(len(classes) + i, *b[1:]) for i, b in enumerate(boxes)]))
            classes += [b[0] for b in boxes]
            targets += list(f)
        n = len(classes)
        extra = {p: [(n, *r[1:]) for r in rows] for p, rows in extra.items()}
        for path, boxes in self.train_items:
            name = os.path.basename(path)
            if boxes and frame_key(name) in self.hand_boxes:
                file, x, y = self.hand_boxes[frame_key(name)]
                with Image.open(file) as crop, Image.open(path) as im:
                    extra.setdefault(path, []).append((n + 1, x / im.width, y / im.height, min((x + crop.width) / im.width, 1.), min((y + crop.height) / im.height, 1.)))
                hands.add(name)
        m = self.memory
        self.args['_distill'] = dict(
            inst_class=torch.tensor(classes + [nc, nc + 1], device='cuda'), targets=torch.cat([torch.stack(targets), torch.zeros(2, len(targets[0]))]).cuda(),
            rays=F.normalize(torch.cat([torch.from_numpy(m.rays[c]) for c in sorted(m.means)]).float(), dim=1).cuda(),
            ray_class=torch.tensor(sum(([c] * len(m.rays[c]) for c in sorted(m.means)), []), device='cuda'), hands=hands,
            head=self.head_file(self.weights), previous_head=self.head_file(self.previous))
        logging.info(f'task {self.t + 1}: {n} boxes with a teacher feature, hands known in {len(hands)} of {len(items)} frames')
        return items, extra, [str(i) for i in range(n + 2)]

    def pseudo_labels(self):
        """confident boxes of the previous detector that overlap no label; they have no class"""
        out = {}
        for (path, boxes), p in zip(self.train_items, predict(YOLO(self.previous), self.train_items, self.args, None, self.args['pseudo_label_threshold'])):
            if not boxes:
                continue
            if len(p):
                g = np.array([b[1:] for b in boxes])
                p = p[box_iou(p[:, 1:5], g).max(1) < .5]
                if len(p) and self.args['pseudo_overlap'] < 1:    # a piece of a labelled object, or a box around one, is no new object
                    p = p[smaller_share(p[:, 1:5], g).max(1) < self.args['pseudo_overlap']]
            out[path] = [(self.unknown, *r[1:5]) for r in p]
        logging.info(f'task {self.t + 1}: {sum(map(len, out.values()))} pseudo-labels')
        return out

    def network(self, weights):
        return YOLO(weights).model.float().cuda().eval()

    def remember(self):
        """moves the stored cones to the new detector, then writes the classes of the task"""
        rng = np.random.default_rng(self.t)
        if self.args['distill']:                                  # the cones are the teacher's and were written before training: only "how far is far"
            net = self.network(self.weights)
            if self.args['reader']:                               # the last step to the teacher's space, fitted on sums over all boxes so far
                seen = [x for x in self.train_items if x[1]]
                u = distill.features(net, self.head(net), [(p, np.array([v[1:] for v in b])) for p, b in seen], self.args['image_size'], reader='inner')
                sums = self.memory.__dict__.setdefault('reader_sums', distill.Reader(self.args['reader']))
                sums.add(u, torch.cat([self.table[frame_key(p)] for p, _ in seen]))
                self.memory.reader = sums.fitted()
            held = [x for x in ((p, [v for v in b if v[0] in self.memory.means]) for p, b in self.held_out) if x[1]]
            if held:
                h = distill.features(net, self.head(net), [(p, np.array([v[1:] for v in b])) for p, b in held], self.args['image_size'], reader=self.memory.__dict__.get('reader'))
                self.memory.far = {**self.memory.__dict__.get('far', {}), **far(self.memory, h, np.array([v[0] for _, b in held for v in b]))}
                p = self.memory.probabilities(h, sorted(self.memory.means))['fused']
                y = np.array([sorted(self.memory.means).index(v[0]) for _, b in held for v in b])
                logging.info(f'task {self.t + 1}: the student names {100 * (p.argmax(1) == y).mean():.1f} % of the held-out boxes of the task among {len(self.memory.means)} classes')
            return
        items = [x for x in self.train_items if x[1]]
        if self.args['stream'] and self.args['stream_buffer']:    # only the frames still in the buffer at the end of the task exist
            items = sorted(items, key=lambda x: record_key(x[0]))
            items = [items[i] for i in stream_plan(len(items), self.args['batch_size'] // 2, self.args['stream_updates'], self.args['stream_buffer'], self.args['current_seed'])[1]]
        items = [items[i] for i in sorted(rng.choice(len(items), min(self.args['memory_images'], len(items)), replace=False))]
        boxes, labels = [], []
        for _, b in items:
            b = [b[i] for i in rng.choice(len(b), min(16, len(b)), replace=False)]
            lo, size = rng.uniform(0, .7, (4, 2)), rng.uniform(.1, .3, (4, 2))
            boxes.append(np.r_[np.array([v[1:] for v in b]), np.c_[lo, lo + size]])
            labels += [v[0] for v in b] + [-1] * 4
        labels, nets = np.array(labels), [self.network(self.weights)] + ([self.network(self.previous)] if self.previous else [])
        f = box_features(nets, [(p, b) for (p, _), b in zip(items, boxes)], self.args['image_size'])
        if self.previous and self.memory.means:
            parts, at = [], 0
            new, old, error, weight = f[0].double(), f[1].double(), [], None
            if self.made is not None:                             # the made images count for made_share of the fit
                r = torch.rand(len(self.made[0]), 4, 2) * .7
                regions = torch.cat([torch.tensor(MADE_BOX)[None, None].expand(len(r), 1, 4), torch.cat([r, r + .1 + .2 * torch.rand(len(r), 4, 2)], 2)], 1) * MADE_SIZE
                with torch.no_grad():
                    m = [torch.cat([tensor_features(n, x.cuda().float() / 255, g.cuda()).cpu() for x, g in zip(self.made[0].split(64), regions.split(64))]) for n in nets]
                share = self.args['made_share']
                weight = torch.cat([torch.full((len(new),), (1 - share) / len(new)), torch.full((len(m[0]),), share / len(m[0]))]).double()
                groups = torch.cat([torch.full((len(new),), -1), (torch.arange(len(m[0])) // regions.shape[1]) % 2])   # made images in two halves
                new, old = torch.cat([new, m[0].double()]), torch.cat([old, m[1].double()])
            for d in ([new.shape[1]] if self.args['joint_map'] else [d for d in self.dims(nets[0]) for _ in range(2)]):
                if self.args['map_choice'] and self.made is not None:
                    (A, b), way, tried = chosen_map(old[:, at:at + d], new[:, at:at + d], weight, groups)
                    logging.info(f'task {self.t + 1}: map fitted by {way}; error on left-out made images {dict(zip(map(str, WAYS), np.round(tried, 3).tolist()))}')
                else:
                    A, b = linear(old[:, at:at + d], new[:, at:at + d], weight)
                error.append(float(((old[:, at:at + d] @ A + b - new[:, at:at + d]).pow(2).mean(0) / new[:, at:at + d].var(0).clamp(min=1e-8)).mean()))
                parts.append((A, b))
                at += d
            self.memory.move(torch.block_diag(*[A for A, _ in parts]), torch.cat([b for _, b in parts]))
            logging.info(f'task {self.t + 1}: cones of {len(self.memory.means)} classes moved; error of the map per layer {np.round(error, 3).tolist()}')
        self.memory.write(f[0][torch.from_numpy(labels >= 0)], labels[labels >= 0])
        held = [(p, [v for v in b if v[0] in self.memory.means]) for p, b in self.held_out]
        held = [x for x in held if x[1]]
        if held:                                                  # frames of the task's recordings that were not trained on: one number per class
            h = box_features(nets[:1], [(p, np.array([v[1:] for v in b])) for p, b in held], self.args['image_size'])[0]
            self.memory.far = {**self.memory.__dict__.get('far', {}), **far(self.memory, h, np.array([v[0] for _, b in held for v in b]))}
        logging.info(f'task {self.t + 1}: {int((labels >= 0).sum())} boxes of {len(items)} images written, {len(self.memory.means)} classes in the cones')

    @staticmethod
    def dims(net):
        store = {}
        hooks = [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o.shape[1])) for i in LAYERS]
        with torch.no_grad():
            net(torch.zeros(1, 3, 64, 64, device='cuda'))
        [h.remove() for h in hooks]
        return [store[i] for i in LAYERS]

    def eval_task(self):
        seen, test = [c for c in self.data.seen(self.t) if c in self.memory.means], self.data.test   # all of them, unless the data were cut for a test
        found = predict(self.model, test, self.args)
        net, items = self.network(self.weights), [(path, p[:, 1:5]) for (path, _), p in zip(test, found)]
        f = distill.features(net, self.head(net), items, self.args['image_size'], reader=self.memory.__dict__.get('reader')) if self.args['distill'] else box_features([net], items, self.args['image_size'])[0]
        p = self.memory.probabilities(f, seen)
        out = {k: self.score(name_boxes(found, v, seen)) for k, v in p.items()}
        if len(f):                                                # the same names with the belief of each stream (yolo/distill.py)
            out['fused_bayes'] = self.score(name_boxes(found, distill.along_streams([path for path, _ in test], found, p['fused'], F.normalize(f.float(), dim=1)), seen))
            logging.info(f'task {self.t + 1}: fused {out["fused"]["mAP50"]:.2f}, with the belief of the stream {out["fused_bayes"]["mAP50"]:.2f}')
        for temperature in self.args['reject']:                  # the same readout with "none of these" (see known)
            out[f'known_T{temperature:g}'] = self.score(name_boxes(found, p['fused'] * known(self.memory, f, seen, temperature)[:, None], seen))
        objects = [np.c_[np.zeros(len(g)), g[:, 1:]] for g in (g[np.isin(g[:, 0], seen)] for g in self.data.ground_truth)]
        out['boxes_only'] = {k: v for k, v in score(found, objects, [[0]]).items() if k != 'mAP50_by_task'}
        return out
