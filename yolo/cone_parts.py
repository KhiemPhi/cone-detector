"""Parts and recipes (version 6 of the cone-native detector): one YOLO26, nothing frozen, no stored images or features.

Boxes      the box head learns one class, "object", as in yolo/cone_native.py.
Parts      a vocabulary shared by all classes. A part is a small cone in the feature space of one layer: a ray and a threshold.
           A cell (one of the 7 x 7 RoIAlign cells of a box, layers LAYERS) activates it by how far inside the cone it lies:
               activation = max(0, cosine(cell - centre, ray) - threshold) * length(cell - centre)      (never negative: parts only add)
           Box description = mean and maximum of every part over the cells of the box.
Recipes    a class is written ONCE, as cones (mean, rays, one scatter) over box descriptions, and never moved: no map, no movement.
Training   detection   class-agnostic boxes.
           rebuild     every cell must be a sparse positive mix of the rays of its active parts (no labels).
           JEPA        the batch is seen again at half size with a block of every box greyed out; from the parts of that view a small
                       predictor must give the parts of the hidden cells as the clean view has them (no labels, no pixels).
           cones       a box description must be closer in angle to the rays of its class than to those of every other class, by a
                       margin; the recipes of old classes are fixed targets and samples of them are classified as well.
           meaning     the previous detector with its parts sees the same images (and images made from the old recipes); every part
                       must fire as it did there. The features underneath are free; what a part means is held.
Test       boxes of the detector, described in parts, named by the recipes (top 3 classes, score = box score x class probability).
Per task the log gives: how much of the cells of the new classes the old parts rebuild (the shared share), and after the training how
well the parts of the new detector agree with those of the previous one.
"""
import copy
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

from yolo.cone_native import Boxes, ConeMemory, ConeNative, K, LAYERS, MADE_BOX, MADE_SIZE, MARGIN, SAMPLES, SCALE
from yolo.crop_memory import name_boxes
from yolo.data import write_dataset
from yolo.detector import predict, train_detector
from yolo.evaluation import score
from yolo.learners import finished

PARTS, CELLS = (64, 64, 128), 4096


class PartLayer(torch.nn.Module):
    def __init__(self, dims, parts=PARTS):
        super().__init__()
        self.rays = torch.nn.ParameterList([torch.nn.Parameter(.1 * torch.randn(p, c)) for p, c in zip(parts, dims)])
        self.threshold = torch.nn.ParameterList([torch.nn.Parameter(torch.full((p,), .1)) for p in parts])
        self.predict = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(p, 2 * p, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(2 * p, p, 3, padding=1)) for p in parts])
        for i, c in enumerate(dims):
            self.register_buffer(f'centre{i}', torch.zeros(c))
            self.register_buffer(f'scale{i}', torch.ones(c))
        self.register_buffer('seen', torch.zeros((), dtype=torch.bool))
        self.register_buffer('sizes', torch.tensor([list(parts)]))            # parts per layer, one row per generation (task that added them)
        self.pending = 0

    @classmethod
    def load(cls, dims, state):
        sizes = state['sizes'].tolist() if 'sizes' in state else [[len(state[f'rays.{i}']) for i in range(len(dims))]]
        p = cls(dims, sizes[0])
        for extra in sizes[1:]:
            p.grow(extra)
        p.pending = 0
        p.load_state_dict(state, strict='sizes' in state)
        return p

    def grow(self, extra):
        """a new generation of parts; the old ones keep their place. The predictors of the JEPA term start again."""
        dev = self.rays[0].device
        for i, n in enumerate(extra):
            self.rays[i] = torch.nn.Parameter(torch.cat([self.rays[i].data, .1 * torch.randn(n, self.rays[i].shape[1], device=dev)]))
            self.threshold[i] = torch.nn.Parameter(torch.cat([self.threshold[i].data, torch.full((n,), .1, device=dev)]))
            p = len(self.rays[i])
            self.predict[i] = torch.nn.Sequential(torch.nn.Conv2d(p, 2 * p, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(2 * p, p, 3, padding=1)).to(dev)
        self.sizes = torch.cat([self.sizes, torch.tensor([list(extra)], device=self.sizes.device)])
        self.pending = 1

    def old(self, i):
        """number of parts of layer i that are older than the last generation"""
        return int(self.sizes[:-1, i].sum())

    def order(self):
        """columns of [mean | max per layer] put generation by generation: a description only ever grows at its end"""
        sizes, out = self.sizes.tolist(), []
        total = [sum(g[i] for g in sizes) for i in range(len(sizes[0]))]
        start = [2 * sum(total[:i]) for i in range(len(total))]
        for g in range(len(sizes)):
            for i in range(len(total)):
                a = sum(v[i] for v in sizes[:g])
                out += list(range(start[i] + a, start[i] + a + sizes[g][i])) + list(range(start[i] + total[i] + a, start[i] + total[i] + a + sizes[g][i]))
        return torch.tensor(out, device=self.sizes.device)

    def width(self, generations=None):
        return 2 * int(self.sizes[:generations].sum())

    @torch.no_grad()
    def observe(self, grids):
        """the frame of the cells follows the network (running mean and deviation per channel); the first call starts the rays on cells"""
        for i, g in enumerate(grids):
            x = g.permute(0, 2, 3, 1).reshape(-1, g.shape[1]).float()
            centre, scale = x.mean(0), x.std(0).clamp(min=1e-4) * x.shape[1] ** .5
            m = .99 if self.seen else 0.
            getattr(self, f'centre{i}').mul_(m).add_((1 - m) * centre)
            getattr(self, f'scale{i}').mul_(m).add_((1 - m) * scale)
            if not self.seen:
                self.rays[i].copy_(((x - centre) / scale)[torch.randint(len(x), (len(self.rays[i]),), device=x.device)])
            elif self.pending:                                    # new parts start on cells of the new task
                n = int(self.sizes[-1, i])
                z = (x - getattr(self, f'centre{i}')) / getattr(self, f'scale{i}')
                self.rays[i][-n:].copy_(z[torch.randint(len(z), (n,), device=x.device)])
        self.seen.fill_(True)
        self.pending = 0

    def cells(self, i, g):
        """(n, C, 7, 7) -> standardised cells (n 49, C), activations (n 49, P)"""
        z = (g.permute(0, 2, 3, 1).reshape(-1, g.shape[1]).float() - getattr(self, f'centre{i}')) / getattr(self, f'scale{i}')
        a = F.relu(F.normalize(z, dim=1) @ F.normalize(self.rays[i], dim=1).T - self.threshold[i]) * z.norm(dim=1, keepdim=True)
        return z, a

    def rebuild(self, i, a):
        return a @ F.normalize(self.rays[i], dim=1)

    def forward(self, grids):
        """box descriptions (n, 2 sum P) and the activations per layer (n, 49, P)"""
        acts = [self.cells(i, g)[1].view(len(g), 49, -1) for i, g in enumerate(grids)]
        return torch.cat([v for a in acts for v in (a.mean(1), a.amax(1))], 1)[:, self.order()], acts


def grids(maps, rois, width):
    return [torchvision.ops.roi_align(maps[i].float(), rois, 7, maps[i].shape[3] / width, 2, True) for i in LAYERS]


def hooked(net, store):
    return [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]


def rois_of(boxes):
    """(n, k, 4) pixel boxes -> (n k, 5)"""
    return torch.cat([torch.arange(len(boxes), device=boxes.device).repeat_interleave(boxes.shape[1])[:, None].float(), boxes.flatten(0, 1)], 1)


@torch.no_grad()
def describe(net, parts, items, size, workers=6, rebuilt=False):
    """(boxes, D) descriptions of all boxes, in order; with `rebuilt` also the share of the cells the parts rebuild"""
    store, out, err, tot = {}, [], 0., 0.
    hooks = hooked(net, store)
    for x, b in torch.utils.data.DataLoader(Boxes(items, size), 1, num_workers=workers, collate_fn=lambda v: v[0]):
        if not len(b):
            continue
        x, b = x[None].cuda(), b.cuda()
        net(x)
        g = grids(store, torch.cat([torch.zeros(len(b), 1, device='cuda'), b], 1), x.shape[3])
        out.append(parts(g)[0].cpu())
        if rebuilt:
            for i, v in enumerate(g):
                z, a = parts.cells(i, v)
                err, tot = err + float((parts.rebuild(i, a) - z).pow(2).sum()), tot + float(z.pow(2).sum())
    [h.remove() for h in hooks]
    f = torch.cat(out) if out else torch.zeros(0, 0)
    return (f, 100 * (1 - err / max(tot, 1e-9))) if rebuilt else f


def make_images(net, parts, memory, per_class, steps):
    """images whose central box has the strongest rays of each recipe as description under `net` and `parts`: uint8 on the cpu, classes"""
    targets, classes = [], []
    for c in sorted(memory.means):
        k = np.argsort(-memory.weights[c])[:per_class]
        targets.append(torch.from_numpy(memory.rays[c][k]))
        classes += [c] * len(k)
    targets, s, stats, store = torch.cat(targets).float().cuda(), memory.spread().float().cuda(), [], {}
    hooks = hooked(net, store) + [m.register_forward_hook(lambda m, a, o: stats.append((a[0].float().mean((0, 2, 3)) - m.running_mean).norm() + (a[0].float().var((0, 2, 3)) - m.running_var).norm()) if a[0].requires_grad else None)
                                  for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    box, out, fits = torch.tensor(MADE_BOX, device='cuda') * MADE_SIZE, [], []
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    for t in targets.split(32):
        w = torch.zeros(len(t), 3, MADE_SIZE, MADE_SIZE, device='cuda').normal_(0, .5).requires_grad_(True)
        opt = torch.optim.Adam([w], .05)
        for _ in range(steps):
            stats.clear()
            dx, dy = np.random.randint(-16, 17, 2).tolist()
            x = torch.roll(torch.sigmoid(w), (dy, dx), (2, 3))
            net(x)
            f = parts(grids(store, rois_of((box + torch.tensor([dx, dy, dx, dy], device='cuda'))[None, None].expand(len(x), 1, 4)), MADE_SIZE))[0]
            fit = ((f - t) / s).pow(2).mean()
            tv = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
            loss = fit + .05 * torch.stack(stats).mean() + .5 * tv
            opt.zero_grad(), loss.backward(), opt.step()
        out.append((torch.sigmoid(w.detach()) * 255).round().byte().cpu())
        fits.append(float(F.cosine_similarity(f.detach() / s, t / s).mean()))
    [h.remove() for h in hooks]
    stats.clear()
    logging.info(f'{len(targets)} images made from the recipes of {len(memory.means)} classes; cosine of their descriptions to the rays {np.mean(fits):.3f}')
    return torch.cat(out), torch.tensor(classes)


class PartLoss:
    """the detection loss on class-agnostic labels plus the terms of the parts; called by the model after its forward pass"""

    def __init__(self, model, base, previous, old_parts, memory, n_classes, args, made=None):
        self.model, self.base, self.nc, self.args, self.made, self.new, self.old, self.log, self.ready = model, base, n_classes, args, made, {}, {}, [], False
        self.memory = memory if memory is not None and memory.means else None
        self.teacher = YOLO(previous).model.float().cuda().eval().requires_grad_(False) if previous else None
        self.old_parts = old_parts
        hooked(model, self.new)
        if self.teacher:
            hooked(self.teacher, self.old)

    def update(self):
        self.base.update()

    def build(self):
        dims = [self.new[i].shape[1] for i in LAYERS]
        self.parts = PartLayer(dims).cuda() if self.old_parts is None else PartLayer.load(dims, self.old_parts.state_dict()).cuda()
        self.grown = bool(self.old_parts is not None and self.args['grow'])
        if self.grown:
            self.parts.grow(self.args['grow'])
        self.kept = [self.parts.old(i) if self.grown else len(r) for i, r in enumerate(self.parts.rays)]       # parts with a teacher, per layer
        self.average = copy.deepcopy(self.parts).requires_grad_(False)       # follows the parts as the trainer's average follows the detector
        D = self.parts.width()
        self.wide = 0
        self.rays = torch.nn.Parameter(.01 * torch.randn(self.nc, K, D, device='cuda'))
        self.seen, self.center, self.scale = torch.zeros(self.nc, dtype=torch.bool, device='cuda'), None, None
        if self.memory:
            m = self.memory
            self.q = sorted(m.means)
            self.qt = torch.tensor(self.q, device='cuda')
            self.old_points = torch.stack([torch.from_numpy(m.rays[c])[torch.arange(K) % len(m.rays[c])] for c in self.q]).float().cuda()
            self.old_weights = [m.weights[c] / m.weights[c].sum() for c in self.q]
            val, vec = torch.linalg.eigh(m.scatter / sum(m.counts.values()))
            self.root = (vec * val.clamp(min=0).sqrt()).T.float().cuda()
            self.seen[self.qt] = True
            s = m.spread().float().cuda()                         # the frame of the recipes is fixed by the memory: it must not move either
            self.center, self.scale = torch.stack([m.means[c] for c in self.q]).float().cuda().mean(0), s
            self.wide = D - len(s)                                # columns of the new parts: the old recipes are zero there
            pad = lambda v: F.pad(v, (0, self.wide))
            self.old_points, self.root, self.center, self.scale = pad(self.old_points), pad(self.root), pad(self.center), torch.cat([s, s.new_full((self.wide,), float(s.median()))])
        self.optimizer, self.ready = torch.optim.AdamW([self.rays] + list(self.parts.parameters()), 1e-3, weight_decay=0.), True

    def cones(self, fresh, y):
        z, q = fresh[:0], []
        with torch.no_grad():
            if self.memory:
                q = np.random.randint(len(self.q), size=SAMPLES)
                at = [np.random.choice(len(self.old_weights[v]), p=self.old_weights[v]) % K for v in q]
                z = self.old_points[torch.from_numpy(q).cuda(), torch.tensor(at, device='cuda')] + torch.randn(SAMPLES, len(self.root), device='cuda') @ self.root
                if self.wide:                                     # the frame of the new columns follows what the new parts do on the new boxes
                    self.scale[-self.wide:] = .99 * self.scale[-self.wide:] + .01 * fresh[:, -self.wide:].detach().std(0).clamp(min=1e-4)
            else:                                                 # first task: the frame is learned with the parts
                center, scale = fresh.detach().mean(0), fresh.detach().std(0)
                if self.center is None:
                    self.center, self.scale = center, scale
                self.center, self.scale = .99 * self.center + .01 * center, .99 * self.scale + .01 * scale
            floor = .05 * float(self.scale.median()) + 1e-6
            self.seen[y] = True
        unit = lambda v: F.normalize((v - self.center) / self.scale.clamp(min=floor), dim=-1)
        R = F.normalize(self.rays, dim=2)
        if self.memory:
            R = R.index_copy(0, self.qt, unit(self.old_points))
        t = torch.cat([y, self.qt[torch.from_numpy(q).cuda()]]) if len(z) else y
        cos = torch.einsum('nd,ckd->nck', unit(torch.cat([fresh, z])), R)
        s = (torch.softmax(10 * cos, 2) * cos).sum(2) - MARGIN * F.one_hot(t, self.nc)
        return F.cross_entropy((SCALE * s).masked_fill(~self.seen, -1e4), t)

    def quiet(self, x):
        """a second pass of the detector that leaves its batch-norm statistics alone"""
        bn = [m for m in self.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        for m in bn:
            m.training = False
        self.model(x)
        for m in bn:
            m.training = True

    def meaning(self, mine, theirs):
        """every part fires as it did in the previous detector"""
        flat = lambda v: v.reshape(-1, v.shape[-1]).mean(0)             # the average firing of a part: a common offset moves every old box off its recipe
        return sum((a - b).pow(2).mean() / b.pow(2).mean().clamp(min=1e-6) + self.args['offset_weight'] * (flat(a) - flat(b)).pow(2).mean() / flat(b).pow(2).mean().clamp(min=1e-6)
                   for a, b in zip(mine, theirs)) / len(mine)

    def __call__(self, preds, batch):
        loss, items = self.base(preds, dict(batch, cls=torch.zeros_like(batch['cls'])))
        if not torch.is_grad_enabled():
            return loss, items
        img, a = batch['img'], self.args
        if self.teacher:
            with torch.no_grad():
                self.teacher(img)
        if not self.ready:
            self.build()
        zero = torch.zeros((), device='cuda')
        rebuild = cone = meaning = jepa = dense = zero
        b, j, cls = batch['bboxes'].cuda().float(), batch['batch_idx'].cuda().long().view(-1), batch['cls'].cuda().long().view(-1)
        if len(b) < 4:
            self.log.append([float(loss.sum()) / len(img), 0., 0., 0., 0.])
            return loss.sum(), items
        k = torch.randperm(len(b), device='cuda')[:SAMPLES]
        b, j, cls = torch.cat([b[k, :2] - b[k, 2:] / 2, b[k, :2] + b[k, 2:] / 2], 1), j[k], cls[k]
        rois = torch.cat([j[:, None].float(), b * img.shape[3]], 1)
        with torch.autocast('cuda', enabled=False):
            g = grids(self.new, rois, img.shape[3])
            self.parts.observe(g)
            desc, acts = self.parts(g)
            for i, v in enumerate(g):                                 # rebuild: a cell is a sparse positive mix of its parts
                z, act = self.parts.cells(i, v)
                pick = torch.randint(len(z), (CELLS,), device='cuda')
                rebuild = rebuild + ((self.parts.rebuild(i, act[pick]) - z[pick]).pow(2).sum(1).mean() / z[pick].pow(2).sum(1).mean().clamp(min=1e-6)
                                     + a['sparse'] * act[pick].sum(1).mean() / z[pick].norm(dim=1).mean().clamp(min=1e-6)) / len(g)
            if self.teacher:
                with torch.no_grad():
                    theirs = self.old_parts(grids(self.old, rois, img.shape[3]))[1]
                meaning = self.meaning([v[..., :n] for v, n in zip(acts, self.kept)], theirs)
                if a['dense_weight']:                                 # the same at cells anywhere in the image, not only inside the boxes
                    mine, old = [], []
                    for i, l in enumerate(LAYERS):
                        at = torch.randint(self.new[l].shape[0] * self.new[l].shape[2] * self.new[l].shape[3], (CELLS,), device='cuda')
                        cell = lambda m: m.permute(0, 2, 3, 1).reshape(-1, m.shape[1])[at][:, :, None, None]
                        mine.append(self.parts.cells(i, cell(self.new[l]))[1][:, :self.kept[i]])
                        with torch.no_grad():
                            old.append(self.old_parts.cells(i, cell(self.old[l]))[1])
                    dense = self.meaning(mine, old)
            labelled = cls < self.nc                                  # pseudo-labels have no class
            if self.grown:                                            # new classes are told apart by the new parts: nothing pushes on the old ones
                desc = torch.cat([desc[:, :-self.wide].detach(), desc[:, -self.wide:]], 1)
            fresh, y = desc[labelled], cls[labelled]
            clean = [v.detach() for v in acts]
        # JEPA: half size, a block of every box greyed out; the parts of the hidden cells are predicted from the rest
        if a['jepa_weight']:
            x = F.interpolate(img.float(), scale_factor=a['jepa_scale'], mode='bilinear', align_corners=False) if a['jepa_scale'] != 1 else img.float().clone()
            h, w = torch.randint(3, 6, (len(b), 2), device='cuda').unbind(1)
            r0, c0 = (torch.rand(len(b), device='cuda') * (8 - h)).long(), (torch.rand(len(b), device='cuda') * (8 - w)).long()
            rows = torch.arange(7, device='cuda')
            hidden = ((rows[None, :, None] >= r0[:, None, None]) & (rows[None, :, None] < (r0 + h)[:, None, None])
                      & (rows[None, None, :] >= c0[:, None, None]) & (rows[None, None, :] < (c0 + w)[:, None, None]))        # (n, 7, 7)
            px = b * x.shape[3]
            bw, bh = (px[:, 2] - px[:, 0]) / 7, (px[:, 3] - px[:, 1]) / 7
            block = torch.stack([j, px[:, 1] + r0 * bh, px[:, 1] + (r0 + h) * bh + 1, px[:, 0] + c0 * bw, px[:, 0] + (c0 + w) * bw + 1], 1).long().clamp(min=0).tolist()
            for n, y0, y1, x0, x1 in block:
                x[n, :, y0:y1, x0:x1] = 114 / 255
            if a['jepa_detach']:                                      # the hidden view teaches the parts and the predictor, not the detector
                with torch.no_grad():
                    self.quiet(x)
            else:
                self.quiet(x)
            with torch.autocast('cuda', enabled=False):
                seen = self.parts(grids(self.new, torch.cat([j[:, None].float(), px], 1), x.shape[3]))[1]
                for i, (v, t) in enumerate(zip(seen, clean)):
                    p = self.parts.predict[i](v.view(len(v), 7, 7, -1).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)[hidden]
                    t = t.view(len(t), 7, 7, -1)[hidden]
                    jepa = jepa + (p - t).pow(2).mean() / t.pow(2).mean().clamp(min=1e-6) / len(seen)
        # images made from the old recipes: the parts must fire on them as they did; optionally they count as examples of their class
        if self.made is not None and self.teacher:
            n = a['made_batch']
            k = torch.randint(len(self.made[0]), (n,))
            dx, dy = np.random.randint(-32, 33, 2).tolist()
            x = torch.roll(self.made[0][k].cuda().float() / 255, (dy, dx), (2, 3))
            with torch.no_grad():
                self.teacher(x)
            self.quiet(x)
            with torch.autocast('cuda', enabled=False):
                box = torch.tensor(MADE_BOX, device='cuda') * MADE_SIZE + torch.tensor([dx, dy, dx, dy], device='cuda')
                r = torch.cat([torch.arange(n, device='cuda')[:, None].float(), box[None].expand(n, 4)], 1)
                d2, mine = self.parts(grids(self.new, r, MADE_SIZE))
                with torch.no_grad():
                    theirs = self.old_parts(grids(self.old, r, MADE_SIZE))[1]
                meaning = meaning + a['made_weight'] * self.meaning([v[..., :n] for v, n in zip(mine, self.kept)], theirs)
                if self.grown:                                        # the new parts stay silent on what the old recipes describe
                    meaning = meaning + a['made_weight'] * sum(v[..., n:].abs().mean() / v[..., :n].abs().mean().clamp(min=1e-6) for v, n in zip(mine, self.kept)) / len(mine)
                    d2 = torch.cat([d2[:, :-self.wide].detach(), d2[:, -self.wide:]], 1)
                if a['made_cone']:
                    fresh, y = torch.cat([fresh, d2]), torch.cat([y, self.made[1][k].cuda()])
        with torch.autocast('cuda', enabled=False):
            if len(y) > 1:
                cone = self.cones(fresh, y)
            extra = a['rebuild_weight'] * rebuild + a['cone_weight'] * cone + a['meaning_weight'] * meaning + a['dense_weight'] * dense + a['jepa_weight'] * jepa
        self.log.append([float(loss.sum()) / len(img), float(rebuild), float(cone), float(meaning) + float(dense), float(jepa)])
        return loss.sum() + extra * len(img), items


def part_trainer(previous, old_parts, memory, n_classes, args, made, file):
    class Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = DetectionModel(cfg, nc=1, ch=self.data['channels'], verbose=False)
            if weights:
                model.load(weights)
            return model

        def set_model_attributes(self):
            super().set_model_attributes()
            self.model.nc, self.model.names = 1, {0: 'object'}

        def _setup_train(self, *a, **k):
            super()._setup_train(*a, **k)
            self.cones = self.model.criterion = PartLoss(self.model, self.model.init_criterion(), previous, old_parts, memory, n_classes, args, made)
            self.add_callback('on_train_epoch_end', lambda t: (logging.info('  epoch %d: detection %.3f, rebuild %.3f, cones %.3f, meaning %.3f, JEPA %.3f' % (t.epoch + 1, *np.mean(t.cones.log, 0))), t.cones.log.clear()))
            self.add_callback('on_train_end', lambda t: torch.save(t.cones.average.state_dict(), file))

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
            if self.ema:                                          # the saved detector is the trainer's running average: the parts are averaged alike
                d = self.ema.decay(self.ema.updates)
                with torch.no_grad():
                    for avg, now in zip(self.cones.average.state_dict().values(), self.cones.parts.state_dict().values()):
                        avg.copy_(now) if not avg.dtype.is_floating_point else avg.mul_(d).add_((1 - d) * now.detach())
    return Trainer


class ConeParts(ConeNative):
    def __init__(self, args, data):
        super().__init__(args, data)
        self.parts, self.own = None, float('nan')
        for k, v in dict(rebuild_weight=1., sparse=.02, meaning_weight=1., jepa_weight=1., dense_weight=0., grow=None, offset_weight=0., shift=False, gain=False, jepa_scale=.5, jepa_detach=False).items():
            args.setdefault(k, v)

    def part_layer(self, file, net):
        return PartLayer.load(self.dims(net), torch.load(file, map_location='cpu')).cuda().eval().requires_grad_(False)

    def incremental_train(self):
        self.t += 1
        self.train_items, self.held_out = self.data.task_images(self.t)
        self.previous, name, old_parts = self.weights, f'task{self.t + 1}', self.parts
        self.weights = os.path.abspath(os.path.join(self.args['log_dir'], 'runs', name, 'weights', 'last.pt'))
        state, file = os.path.join(self.args['log_dir'], f'memory_task{self.t + 1}.pt'), os.path.join(self.args['log_dir'], f'parts_task{self.t + 1}.pt')
        done = os.path.exists(self.weights) and finished(self.weights) and os.path.exists(file)
        if done and os.path.exists(state):
            logging.info(f'task {self.t + 1}: detector, parts and recipes found, training skipped')
            self.memory.__dict__.update(torch.load(state, weights_only=False))
            self.parts = self.part_layer(file, self.network(self.weights))
        else:
            self.made = None
            if self.previous:
                rng = np.random.default_rng(self.t)
                items = [x for x in self.train_items if x[1]]
                items = [(p, np.array([v[1:] for v in b])) for p, b in (items[i] for i in rng.choice(len(items), min(200, len(items)), replace=False))]
                share = describe(self.network(self.previous), old_parts, items, self.args['image_size'], rebuilt=True)[1]
                logging.info(f'task {self.t + 1}: the old parts rebuild {share:.1f}% of the cells of the new classes (at the end of the last task: {self.own:.1f}% of its own)')
                if self.args['made_per_class']:
                    torch.manual_seed(self.t)
                    self.made = make_images(self.network(self.previous), old_parts, self.memory, self.args['made_per_class'], self.args['made_steps'])
            if not done:
                extra = self.pseudo_labels() if self.previous else {}
                data = write_dataset(os.path.join(self.args['log_dir'], 'data', name), self.train_items, self.held_out, self.data.classes + ['object'], extra)
                train_detector(self.args, data, self.previous or self.args['init'], self.args['log_dir'], name,
                               part_trainer(self.previous, old_parts, self.memory, len(self.data.classes), self.args, self.made, file))
            self.parts = self.part_layer(file, self.network(self.weights))
            self.remember(old_parts)
            torch.save(self.memory.__dict__, state)
        self.model = YOLO(self.weights)

    def remember(self, old_parts):
        """writes the classes of the task, once; nothing that is stored is touched"""
        rng = np.random.default_rng(self.t)
        items = [x for x in self.train_items if x[1]]
        items = [items[i] for i in sorted(rng.choice(len(items), min(self.args['memory_images'], len(items)), replace=False))]
        boxes, labels = [], []
        for _, b in items:
            b = [b[i] for i in rng.choice(len(b), min(16, len(b)), replace=False)]
            boxes.append(np.array([v[1:] for v in b]))
            labels += [v[0] for v in b]
        labels, its = np.array(labels), [(p, b) for (p, _), b in zip(items, boxes)]
        f, self.own = describe(self.network(self.weights), self.parts, its, self.args['image_size'], rebuilt=True)
        wide = f.shape[1] - (len(next(iter(self.memory.means.values()))) if self.memory.means else f.shape[1])
        if wide:                                                  # new parts: the stored recipes are zero there, and stay as written
            m = self.memory
            m.means = {c: F.pad(v, (0, wide)) for c, v in m.means.items()}
            m.rays = {c: np.pad(v, ((0, 0), (0, wide))) for c, v in m.rays.items()}
            m.scatter = F.pad(m.scatter, (0, wide, 0, wide))
        if self.previous and old_parts is not None:
            g = describe(self.network(self.previous), old_parts, its[:300], self.args['image_size'])
            n = len(g)
            if self.args['gain']:                                 # the movement of the recipes: every part keeps its meaning but changes its gain and offset
                u, v = g.double(), f[:n, :g.shape[1]].double()
                k = (((u - u.mean(0)) * (v - v.mean(0))).sum(0) / (u - u.mean(0)).pow(2).sum(0).clamp(min=1e-9)).clamp(.5, 2.)
                k = torch.where(u.std(0) > 1e-6, k, torch.ones_like(k))
                wide = len(next(iter(self.memory.means.values()))) - len(k)
                self.memory.move(torch.diag(F.pad(k, (0, wide), value=1.)), F.pad(v.mean(0) - k * u.mean(0), (0, wide)))
                logging.info(f'task {self.t + 1}: recipes moved part by part: gain {float(k.mean()):.3f} +- {float(k.std()):.3f}, error left {float((u * k + v.mean(0) - k * u.mean(0) - v).pow(2).sum() / v.pow(2).sum()):.4f}')
            elif self.args['shift']:                                # the one movement of the recipes: the average change of a description, seen on the new boxes
                d = (f[:n, :g.shape[1]] - g).double().mean(0)
                self.memory.means = {c: torch.cat([v[:len(d)] + d, v[len(d):]]) for c, v in self.memory.means.items()}
                self.memory.rays = {c: np.concatenate([v[:, :len(d)] + d.numpy(), v[:, len(d):]], 1) for c, v in self.memory.rays.items()}
                logging.info(f'task {self.t + 1}: recipes shifted by the average change, {float(d.norm() / g.double().mean(0).norm()):.3f} of the average description')
            logging.info(f'task {self.t + 1}: descriptions of the new and the previous detector on the boxes of the task: cosine {float(F.cosine_similarity(f[:n, :g.shape[1]], g).mean()):.3f}, '
                         f'error {float((f[:n, :g.shape[1]] - g).pow(2).sum() / g.pow(2).sum()):.3f}' + (f'; the new parts carry {100 * float(f[:, -wide:].pow(2).sum() / f.pow(2).sum()):.1f}% of the description' if wide else ''))
        self.memory.write(f, labels)
        logging.info(f'task {self.t + 1}: {len(labels)} boxes of {len(items)} images written, {len(self.memory.means)} recipes; the parts rebuild {self.own:.1f}% of their cells')

    def eval_task(self):
        seen, test = self.data.seen(self.t), self.data.test
        found = predict(self.model, test, self.args)
        f = describe(self.network(self.weights), self.parts, [(path, p[:, 1:5]) for (path, _), p in zip(test, found)], self.args['image_size'])
        out = {k: self.score(name_boxes(found, v, seen)) for k, v in self.memory.probabilities(f, seen).items()}
        objects = [np.c_[np.zeros(len(g)), g[:, 1:]] for g in (g[np.isin(g[:, 0], seen)] for g in self.data.ground_truth)]
        out['boxes_only'] = {k: v for k, v in score(found, objects, [[0]]).items() if k != 'mAP50_by_task'}
        return out
