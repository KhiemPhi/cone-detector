"""The crop classifier mixed with the cone-native training: the image encoder is not frozen, its cones move, and an anchor keeps
the features of the encoder as it started readable (a linear reader from the present features), as in yolo/cone_native.py.
The training loop is that of yolo/adaptive_crop.py with the anchor term added; that file is left as it is.
python main_anchored_crop.py --config configs/yolo26n/<protocol>_anchored_crop.json"""
import copy
import logging

import numpy as np
import torch
import torch.nn.functional as F

from utils.toolkit import DEVICE
from yolo.adaptive_crop import Crops, K, MARGIN, SAMPLES, SCALE, move
from yolo.cone_native import linear
from yolo.learners import CropClassifier


def adapt(encoder, memory, items, n_classes, args, seed, start):
    """trains encoder.net on the crops of `items`; returns the previous network"""
    torch.manual_seed(seed), np.random.seed(seed)
    rows = [(p, b[1:], b[0]) for p, boxes in items for b in boxes]
    if len(rows) > args['adapt_crops']:
        rows = [rows[i] for i in np.random.choice(len(rows), args['adapt_crops'], replace=False)]
    teacher, net, D = copy.deepcopy(encoder.net).eval().requires_grad_(False), encoder.net.train(), encoder.dim
    loader = torch.utils.data.DataLoader(Crops(rows, encoder.padding), args['adapt_batch'], shuffle=True, drop_last=True, num_workers=args['num_workers'], persistent_workers=True)
    rays = torch.nn.Parameter(.01 * torch.randn(n_classes, K, D, device=DEVICE))
    forth, back = (torch.nn.Linear(D, D).to(DEVICE) for _ in range(2))
    reader = torch.nn.Linear(D, D).to(DEVICE)                      # the anchor: the features of the encoder as it started must stay readable
    for m in (forth, back, reader):
        torch.nn.init.eye_(m.weight), torch.nn.init.zeros_(m.bias)
    seen, old = torch.zeros(n_classes, dtype=torch.bool, device=DEVICE), sorted(memory.means)
    if old:
        qt = torch.tensor(old, device=DEVICE)
        points = torch.stack([torch.from_numpy(memory.rays[c])[torch.arange(K) % len(memory.rays[c])] for c in old]).float().to(DEVICE)
        weights = [memory.weights[c] / memory.weights[c].sum() for c in old]
        val, vec = torch.linalg.eigh(memory.scatter / sum(memory.counts.values()))
        root = (vec * val.clamp(min=0).sqrt()).T.float().to(DEVICE)
        seen[qt] = True
    steps = args['adapt_epochs'] * len(loader)
    opt = torch.optim.AdamW([dict(params=net.parameters(), lr=args['adapt_lr'], weight_decay=0.), dict(params=[rays, *forth.parameters(), *back.parameters(), *reader.parameters()], lr=1e-3, weight_decay=0.)])
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, [args['adapt_lr'], 1e-3], total_steps=steps, pct_start=.1)
    scaler, center = torch.amp.GradScaler(enabled=DEVICE != 'cpu' and str(DEVICE) != 'cpu'), None
    for epoch in range(args['adapt_epochs']):
        log = []
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast('cuda', enabled=scaler.is_enabled()):
                with torch.no_grad():
                    t = teacher(x)
                    first = F.normalize(start(x).float(), dim=1)
                s = net(x)
            t, s = F.normalize(t.float(), dim=1), F.normalize(s.float(), dim=1)
            err = lambda a, b: ((a - b).pow(2).mean(0) / b.detach().var(0).clamp(min=1e-6)).mean()
            movement = err(forth(t), s) + err(back(s), t)
            anchor = err(reader(s), first)
            z, q = s[:0], []
            with torch.no_grad():
                if old:
                    q = np.random.randint(len(old), size=SAMPLES)
                    at = [np.random.choice(len(weights[v]), p=weights[v]) % K for v in q]
                    z = forth(points[torch.from_numpy(q).to(DEVICE), torch.tensor(at, device=DEVICE)] + torch.randn(SAMPLES, D, device=DEVICE) @ root)
                    carried = forth(points.flatten(0, 1)).view(len(old), K, D)
                c = (s.detach().mean(0) + z.mean(0)) / 2 if len(z) else s.detach().mean(0)
                center = c if center is None else .99 * center + .01 * c
                seen[y] = True
            unit = lambda v: F.normalize(v - center, dim=-1)
            R = unit(rays)
            if old:
                R = R.index_copy(0, qt, unit(carried))
            target = torch.cat([y, qt[torch.from_numpy(q).to(DEVICE)]]) if len(z) else y
            cos = torch.einsum('nd,ckd->nck', unit(torch.cat([s, z])), R)
            logit = (torch.softmax(10 * cos, 2) * cos).sum(2) - MARGIN * F.one_hot(target, n_classes)
            cone = F.cross_entropy((SCALE * logit).masked_fill(~seen, -1e4), target)
            loss = args['cone_weight'] * cone + args['move_weight'] * movement + args['anchor_weight'] * anchor
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt), scaler.update(), schedule.step()
            log.append([float(cone), float(movement), float(anchor)])
        logging.info('  encoder, epoch %d: cones %.3f, movement %.4f, start not readable %.4f' % (epoch + 1, *np.mean(log, 0)))
    net.eval()
    return teacher


class AnchoredCrop(CropClassifier):
    def __init__(self, args, data):
        super().__init__(args, data)
        for k, v in dict(adapt_epochs=5, adapt_lr=1e-5, adapt_batch=32, adapt_crops=4000, cone_weight=1., move_weight=1., anchor_weight=5.).items():
            args.setdefault(k, v)
        self.start = None

    def incremental_train(self):
        super().incremental_train()
        if not self.args['adapt_epochs']:
            return
        if self.start is None:                                    # the encoder before any training on the stream
            self.start = copy.deepcopy(self.encoder.net).eval().requires_grad_(False)
        teacher = adapt(self.encoder, self.memory, self.train_items, len(self.data.classes), self.args, self.t, self.start)
        if self.memory.means:
            rng = np.random.default_rng(self.t)
            items = [x for x in self.train_items if x[1]]
            items = [items[i] for i in sorted(rng.choice(len(items), min(1500, len(items)), replace=False))]
            items = [(p, [b[1:] for b in boxes][:16]) for p, boxes in items]
            new = F.normalize(self.encoder(items), dim=1)
            student, self.encoder.net = self.encoder.net, teacher
            old = F.normalize(self.encoder(items), dim=1)
            self.encoder.net = student
            A, b = linear(old, new)
            error = float(((old @ A + b - new).pow(2).mean(0) / new.var(0).clamp(min=1e-12)).mean())
            still = float(((old - new).pow(2).mean(0) / new.var(0).clamp(min=1e-12)).mean())
            move(self.memory, A, b)
            logging.info(f'task {self.t + 1}: cones of {len(self.memory.means)} classes moved; change of the features {still:.3f}, left after the map {error:.3f}')
        del teacher
        torch.cuda.empty_cache()
