"""Prior vocabulary, adapted: the crop classifier with an image encoder that is not frozen.

Boxes      class-agnostic YOLO26, as for the crop classifier.
Vocabulary a pretrained image encoder (ViT). After every task all of its weights are trained on the crops of the task:
           cone loss   a crop feature must be closer in angle to the rays of its class than to those of every other class, by a margin.
                       Rays of the classes of the task are trained; rays of old classes are the stored ones, carried by the map below,
                       and samples of the old cones are classified as well.
           movement    the previous encoder sees the same crops; a linear map old -> new and one back are trained with the encoder and
                       their errors are part of the loss: the vocabulary may change only in a way the stored cones can follow.
Recipes    the class memory of the crop classifier (means, rays, one scatter). After the training the map previous -> new encoder is
           fitted in closed form on the crops of the task and applied to everything stored; then the classes of the task are written.
No images and no features are stored. adapt_epochs = 0 is the crop classifier itself.
"""
import copy
import logging

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ColorJitter

from utils.toolkit import DEVICE
from yolo.cone_native import linear
from yolo.learners import CropClassifier

K, SAMPLES, SCALE, MARGIN = 8, 64, 20., .1


class Crops(torch.utils.data.Dataset):
    """(path, box, label) -> augmented 224 x 224 crop in [-1, 1], label"""

    def __init__(self, rows, padding):
        self.rows, self.padding, self.colour = rows, padding, ColorJitter(.3, .3, .3)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        path, (x1, y1, x2, y2), label = self.rows[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        W, H = im.size
        w, h = x2 - x1, y2 - y1
        pad = self.padding + np.random.uniform(-.08, .15, 4)                       # the box is not always cut the same way
        x1, y1, x2, y2 = max(0, x1 - pad[0] * w), max(0, y1 - pad[1] * h), min(1, x2 + pad[2] * w), min(1, y2 + pad[3] * h)
        left, top = int(x1 * W), int(y1 * H)
        crop = self.colour(im.crop((left, top, max(int(x2 * W), left + 2), max(int(y2 * H), top + 2))).resize((224, 224)))
        x = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255
        return ((x.flip(2) if np.random.rand() < .5 else x) - .5) / .5, label


def move(memory, A, b):
    memory.means = {c: m @ A + b for c, m in memory.means.items()}
    memory.rays = {c: r @ A.numpy() + b.numpy() for c, r in memory.rays.items()}
    memory.scatter = A.T @ memory.scatter @ A


def adapt(encoder, memory, items, n_classes, args, seed):
    """trains encoder.net on the crops of `items`; returns the previous network"""
    torch.manual_seed(seed), np.random.seed(seed)
    rows = [(p, b[1:], b[0]) for p, boxes in items for b in boxes]
    if len(rows) > args['adapt_crops']:
        rows = [rows[i] for i in np.random.choice(len(rows), args['adapt_crops'], replace=False)]
    teacher, net, D = copy.deepcopy(encoder.net).eval().requires_grad_(False), encoder.net.train(), encoder.dim
    loader = torch.utils.data.DataLoader(Crops(rows, encoder.padding), args['adapt_batch'], shuffle=True, drop_last=True, num_workers=args['num_workers'], persistent_workers=True)
    rays = torch.nn.Parameter(.01 * torch.randn(n_classes, K, D, device=DEVICE))
    forth, back = (torch.nn.Linear(D, D).to(DEVICE) for _ in range(2))
    for m in (forth, back):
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
    opt = torch.optim.AdamW([dict(params=net.parameters(), lr=args['adapt_lr'], weight_decay=0.), dict(params=[rays, *forth.parameters(), *back.parameters()], lr=1e-3, weight_decay=0.)])
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, [args['adapt_lr'], 1e-3], total_steps=steps, pct_start=.1)
    scaler, center = torch.amp.GradScaler(enabled=DEVICE != 'cpu' and str(DEVICE) != 'cpu'), None
    for epoch in range(args['adapt_epochs']):
        log = []
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast('cuda', enabled=scaler.is_enabled()):
                with torch.no_grad():
                    t = teacher(x)
                s = net(x)
            t, s = F.normalize(t.float(), dim=1), F.normalize(s.float(), dim=1)
            err = lambda a, b: ((a - b).pow(2).mean(0) / b.detach().var(0).clamp(min=1e-6)).mean()
            movement = err(forth(t), s) + err(back(s), t)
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
            loss = args['cone_weight'] * cone + args['move_weight'] * movement
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt), scaler.update(), schedule.step()
            log.append([float(cone), float(movement)])
        logging.info('  encoder, epoch %d: cones %.3f, movement %.4f' % (epoch + 1, *np.mean(log, 0)))
    net.eval()
    return teacher


class AdaptiveCrop(CropClassifier):
    def __init__(self, args, data):
        super().__init__(args, data)
        for k, v in dict(adapt_epochs=5, adapt_lr=1e-5, adapt_batch=32, adapt_crops=4000, cone_weight=1., move_weight=1.).items():
            args.setdefault(k, v)

    def incremental_train(self):
        super().incremental_train()
        if not self.args['adapt_epochs']:
            return
        teacher = adapt(self.encoder, self.memory, self.train_items, len(self.data.classes), self.args, self.t)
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
