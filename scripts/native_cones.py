"""Adaptive box features with cones that move along. Nothing is frozen.     python scripts/moving_cones.py <gpu> <variant> [--smoke]

Pilot: the detector trained on the lab data learns CORe50 (all layers trained, same images, steps and optimizer for every variant).
  plain       fine-tuning
  move        a copy of the old detector sees the same training images; per layer a linear map old -> new and one back new -> old are learned
              together with the detector, and their errors are part of the loss: features may change, but in a way that cones can follow
  native      cone-native training. The box head learns one class, "object". Classes are learned by a loss on the cones themselves: a box
              feature (centred, scaled, unit length) must be closer in angle to the rays of its class than to those of any other class,
              by a margin. Rays of new classes are trained with the network; rays of old classes are the stored ones, moved by the
              current maps, and samples of the old cones are classified too. Plus the map terms of `move`.
  move_cones  also: a linear classifier over new box features and samples of the old cones, moved by the current maps. Pushes the new
              features away from where the old classes have moved to. The maps get no gradient from this term.
Stored of the old task: per class mean and 8 rays (k-means centres), one pooled spread, at the concatenated layers. No images or features.

After training the map is fitted once more in closed form on CORe50 training boxes (old detector -> new detector) and applied to the
statistics: mean, rays -> A x + b, spread -> A S A'. Scores: naming of labelled test boxes among all classes seen.
"""
import json
import logging
import os
import sys

from oracle_features_collect import RUN, SETS, Load, network, sample
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.cluster import KMeans
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from main_finetune import fix_optimizer
from yolo import detector
from yolo.data import DataManager
from yolo.evaluation import score

torch.cuda.set_per_process_memory_fraction(.25 if '--smoke' in sys.argv else .62)
VARIANT, SMOKE = sys.argv[2], '--smoke' in sys.argv
LAYERS, POINTS, SAMPLES, MOVE, CONE = (4, 6, 8, 9), 1024, 256, 1., .5
OUT = os.path.abspath(f"logs/moving_cones/{VARIANT}{'_smoke' if SMOKE else ''}")
OLD, DATA = RUN['finetune1'], os.path.abspath('logs/yolo26n/sequence/hand-core50-gc6d/finetune_lr002/seed0/data/task2')
EPOCHS = 1 if SMOKE else 8
NATIVE, K, SCALE, MARGIN = VARIANT == 'native', 8, 20., .1


class Memory:
    """per class mean, weighted rays and count; pooled within-class scatter"""

    def __init__(self):
        self.c, self.S = {}, 0.

    def write(self, x, y):
        for q in np.unique(y).tolist():
            z = x[torch.from_numpy(y == q)].double()
            km = KMeans(min(8, len(z)), n_init=4, random_state=0).fit(z.numpy())
            self.c[q] = z.mean(0), torch.from_numpy(km.cluster_centers_).double(), np.bincount(km.labels_, minlength=len(km.cluster_centers_)) / len(z), len(z)
            self.S = self.S + (z - z.mean(0)).T @ (z - z.mean(0))
        return self

    def moved(self, A, b):
        m = Memory()
        m.c, m.S = {q: (u @ A + b, r @ A + b, w, n) for q, (u, r, w, n) in self.c.items()}, A.T @ self.S @ A
        return m

    def joined(self, other):
        m = Memory()
        m.c, m.S = {**self.c, **other.c}, self.S + other.S
        return m

    def name_cone(self, x):
        """angle to the nearest ray, around the mean of the class means"""
        known, n = sorted(self.c), sum(v[3] for v in self.c.values())
        s = (self.S.diagonal() / n).sqrt()
        s = s.clamp(min=.05 * float(s.median()))
        c = torch.stack([self.c[k][0] for k in known]).mean(0)
        u = F.normalize((x.double() - c) / s, dim=1)
        return np.array(known)[torch.stack([(u @ F.normalize((self.c[k][1] - c) / s, dim=1).T).max(1).values for k in known], 1).argmax(1)]

    def name(self, x):
        known, n = sorted(self.c), sum(v[3] for v in self.c.values())
        s = (self.S.diagonal() / n).clamp(min=1e-12).sqrt()
        S = self.S / n / s[:, None] / s
        P = torch.linalg.inv(.7 * S + .3 * torch.eye(len(S), dtype=S.dtype))
        q = x.double() / s
        d = lambda m: q @ (m / s @ P).T - .5 * ((m / s @ P) * (m / s)).sum(1)
        z = lambda v: (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-9)
        fused = z(d(torch.stack([self.c[k][0] for k in known]))) + z(torch.stack([d(self.c[k][1]).max(1).values for k in known], 1))
        return np.array(known)[fused.argmax(1)]


def boxes_features(net, items):
    """{layer: box averages}, labels"""
    store, out, label = {}, {i: [] for i in LAYERS}, []
    hooks = [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]
    with torch.no_grad():
        for x, b, c in torch.utils.data.DataLoader(Load(items), 1, num_workers=4, collate_fn=lambda v: v[0]):
            net(x[None].cuda())
            for i in LAYERS:
                out[i].append(torchvision.ops.roi_align(store[i].float(), [b.cuda()], 7, store[i].shape[3] / x.shape[2], 2, True).mean((2, 3)).cpu())
            label.append(c)
    [h.remove() for h in hooks]
    return {i: torch.cat(v) for i, v in out.items()}, torch.cat(label).numpy()


class Follow:
    """the detection loss plus the terms above; called by the model after its forward pass"""

    def __init__(self, model, base, memory):
        self.base, self.memory, self.new, self.old, self.log = base, memory, {}, {}, []
        self.nc, self.center = model.model[-1].nc, None
        self.teacher = YOLO(OLD).model.float().cuda().eval().requires_grad_(False)
        for i in LAYERS:
            model.model[i].register_forward_hook(lambda _, a, o, i=i: self.new.__setitem__(i, o))
            self.teacher.model[i].register_forward_hook(lambda _, a, o, i=i: self.old.__setitem__(i, o))
        self.maps = None

    def update(self):
        self.base.update()

    def build(self, dims):
        identity = lambda d: torch.nn.Linear(d, d).cuda()
        self.maps, self.back = ({i: identity(d) for i, d in dims.items()} for _ in range(2))
        for m in [*self.maps.values(), *self.back.values()]:
            torch.nn.init.eye_(m.weight), torch.nn.init.zeros_(m.bias)
        params = [p for m in [*self.maps.values(), *self.back.values()] for p in m.parameters()]
        self.dims = [dims[i] for i in LAYERS]
        if VARIANT in ('move_cones', 'native'):
            self.q = sorted(self.memory.c)
            val, vec = torch.linalg.eigh(self.memory.S / sum(v[3] for v in self.memory.c.values()))
            self.root = (vec * val.clamp(min=0).sqrt()).T.float().cuda()
            if NATIVE:
                n = sum(v[3] for v in self.memory.c.values())
                sd = (self.memory.S.diagonal() / n).sqrt()
                self.scale = sd.clamp(min=.05 * float(sd.median())).float().cuda()
                self.old_points = torch.stack([self.memory.c[v][1][torch.arange(K) % len(self.memory.c[v][1])] for v in self.q]).float().cuda()
                self.qt = torch.tensor(self.q, device='cuda')
                self.seen = torch.zeros(self.nc, dtype=torch.bool, device='cuda')
                self.seen[self.qt] = True
                self.rays = torch.nn.Parameter(.01 * torch.randn(self.nc, K, sum(self.dims), device='cuda'))
                params += [self.rays]
            else:
                self.norm = torch.nn.BatchNorm1d(sum(dims.values())).cuda()
                self.head = torch.nn.Linear(sum(dims.values()), 1000).cuda()
                params += [*self.norm.parameters(), *self.head.parameters()]
        self.optimizer = torch.optim.AdamW(params, 1e-3, weight_decay=0.)

    def native(self, fresh, z, y, q):
        Q, D = len(self.q), fresh.shape[1]
        with torch.no_grad():
            pts = torch.cat([self.maps[i](v) for i, v in zip(LAYERS, self.old_points.view(Q * K, D).split(self.dims, 1))], 1).view(Q, K, D)
            both = (fresh.detach().mean(0) + z.mean(0)) / 2
            self.center = both if self.center is None else .99 * self.center + .01 * both
            self.seen[y] = True
        unit = lambda v: F.normalize((v - self.center) / self.scale, dim=-1)
        R = F.normalize(self.rays, dim=2).index_copy(0, self.qt, unit(pts))
        t = torch.cat([y, torch.tensor(q, device='cuda')])
        cos = torch.einsum('nd,ckd->nck', unit(torch.cat([fresh, z])), R)
        s = (torch.softmax(10 * cos, 2) * cos).sum(2) - MARGIN * F.one_hot(t, self.nc)
        return F.cross_entropy((SCALE * s).masked_fill(~self.seen, -1e4), t)

    def __call__(self, preds, batch):
        loss, items = self.base(preds, dict(batch, cls=torch.zeros_like(batch['cls'])) if NATIVE else batch)
        if not torch.is_grad_enabled():
            return loss, items
        img = batch['img']
        with torch.no_grad():
            self.teacher(img)
        if self.maps is None:
            self.build({i: self.new[i].shape[1] for i in LAYERS})
        with torch.autocast('cuda', enabled=False):
            b, j = batch['bboxes'].cuda().float(), batch['batch_idx'].cuda().long().view(-1)
            k = torch.randint(len(b), (POINTS,), device='cuda')
            p = torch.cat([b[k, :2] + (torch.rand(POINTS, 2, device='cuda') - .5) * b[k, 2:], torch.rand(POINTS, 2, device='cuda')]).clamp(0, .9999)
            at = torch.cat([j[k], torch.randint(len(img), (POINTS,), device='cuda')])
            forth = back = 0.
            for i in LAYERS:
                h, w = self.new[i].shape[2:]
                r, c = (p[:, 1] * h).long(), (p[:, 0] * w).long()
                n, o = self.new[i][at, :, r, c].float(), self.old[i][at, :, r, c].float()
                forth = forth + ((self.maps[i](o) - n).pow(2).mean(0) / n.detach().var(0).clamp(min=1e-4)).mean() / len(LAYERS)
                back = back + ((self.back[i](n) - o).pow(2).mean(0) / o.var(0).clamp(min=1e-4)).mean() / len(LAYERS)
            extra, cone = MOVE * (forth + back), torch.zeros((), device='cuda')
            if VARIANT in ('move_cones', 'native') and len(b) > 1:
                k = torch.randperm(len(b), device='cuda')[:SAMPLES]
                size = img.shape[3]
                xy = torch.cat([b[k, :2] - b[k, 2:] / 2, b[k, :2] + b[k, 2:] / 2], 1) * size
                fresh = torch.cat([torchvision.ops.roi_align(self.new[i].float(), torch.cat([j[k, None].float(), xy], 1), 7, self.new[i].shape[3] / size, 2, True).mean((2, 3)) for i in LAYERS], 1)
                q = [self.q[v] for v in np.random.randint(len(self.q), size=SAMPLES)]
                rays = torch.stack([self.memory.c[v][1][np.random.choice(len(self.memory.c[v][1]), p=self.memory.c[v][2])] for v in q]).float().cuda()
                z = rays + torch.randn(SAMPLES, len(self.root), device='cuda') @ self.root
                with torch.no_grad():
                    z = torch.cat([self.maps[i](v) for i, v in zip(LAYERS, z.split([self.new[i].shape[1] for i in LAYERS], 1))], 1)
                y = batch['cls'].cuda().long().view(-1)[k]
                cone = self.native(fresh, z, y, q) if NATIVE else F.cross_entropy(self.head(self.norm(torch.cat([fresh, z]))), torch.cat([batch['cls'].cuda().long().view(-1)[k], torch.tensor(q, device='cuda')]))
                extra = extra + (1. if NATIVE else CONE) * cone
        self.log.append([float(loss.sum()) / len(img), float(forth), float(back), float(cone)])
        return loss.sum() + extra * len(img), items


def trainer(memory):
    class Trainer(DetectionTrainer):
        def _setup_train(self, *a, **k):
            super()._setup_train(*a, **k)
            self.follow = self.model.criterion = Follow(self.model, self.model.init_criterion(), memory)
            self.add_callback('on_train_epoch_end', lambda t: (logging.info('epoch %d: detection %.3f, old->new error %.3f, new->old error %.3f, cones %.3f' % (t.epoch + 1, *np.mean(t.follow.log, 0))), t.follow.log.clear()))

        def optimizer_step(self):
            o = self.follow.optimizer
            self.scaler.unscale_(o)
            self.scaler.step(o)
            o.zero_grad()
            super().optimizer_step()
    return Trainer


def linear(u, v, toward):
    """ridge map u -> v per standardised channel; toward: what directions without data fall back to (0: nothing, 1: unchanged)"""
    mu, mv, s = u.mean(0), v.mean(0), u.std(0).clamp(min=1e-6)
    a, I = (u - mu) / s, torch.eye(u.shape[1], dtype=u.dtype)
    B0 = toward * torch.diag(s)
    W = B0 + torch.linalg.solve(a.T @ a + .01 * len(a) * I, a.T @ (v - mv - a @ B0))
    A = W / s[:, None]
    return A, mv - mu @ A


def main():
    os.makedirs(OUT, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True, handlers=[logging.FileHandler(OUT + '/train.log'), logging.StreamHandler(sys.stdout)])
    data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
    items = sample(data)
    old = network('finetune1')
    O = {k: boxes_features(old, items[k]) for k in ((d, p) for d in SETS[:2] for p in ('train', 'test'))}
    cat = lambda f, use=LAYERS: torch.cat([f[i] for i in use], 1)
    memory = Memory().write(cat(O['hand', 'train'][0]), O['hand', 'train'][1])
    logging.info(f'{VARIANT}: {len(memory.c)} lab classes stored')
    weights = os.path.join(OUT, 'runs', 'task2', 'weights', 'last.pt')
    if not (os.path.exists(weights) and torch.load(weights, map_location='cpu', weights_only=False)['epoch'] == -1):
        fix_optimizer(dict(optimizer='AdamW', lr0=.002, momentum=.9, warmup_bias_lr=0., **(dict(fraction=.03) if SMOKE else {})))
        yaml = [os.path.join(DATA, f) for f in os.listdir(DATA) if f.endswith('.yaml')]
        assert len(yaml) == 1, yaml
        a = dict(epochs=EPOCHS, image_size=640, batch_size=8 if SMOKE else 32, current_seed=0, num_workers=2 if SMOKE else 6)
        weights = detector.train_detector(a, yaml[0], OLD, OUT, 'task2', None if VARIANT == 'plain' else trainer(memory))
    new = YOLO(weights).model.float().cuda().eval()
    N = {k: boxes_features(new, items[k]) for k in O}
    result = {}
    for name, use in [(str(i), (i,)) for i in LAYERS] + [('all', LAYERS)]:
        sets = {d: O[d, 'test'][1] for d in SETS[:2]}
        o, n = ({k: cat(v[0], use).double() for k, v in f.items()} for f in (O, N))
        ytr = {d: O[d, 'train'][1] for d in SETS[:2]}
        was, fresh = Memory().write(o['hand', 'train'], ytr['hand']), Memory().write(n['core50', 'train'], ytr['core50'])
        rows = dict(old_detector=(was.joined(Memory().write(o['core50', 'train'], ytr['core50'])), o), stale=(was.joined(fresh), n))
        for key, toward in (('moved', 0.), ('moved_identity', 1.)):
            parts = [linear(O['core50', 'train'][0][i].double(), N['core50', 'train'][0][i].double(), toward) for i in use]
            rows[key] = was.moved(torch.block_diag(*[A for A, _ in parts]), torch.cat([b for _, b in parts])).joined(fresh), n
        rows['rebuilt'] = Memory().write(n['hand', 'train'], ytr['hand']).joined(fresh), n
        result[name] = {}
        for key, (m, f) in rows.items():
            acc = {}
            for d, y in sets.items():
                k = np.isin(y, list(m.c))
                hit = m.name(f[d, 'test'])[k] == y[k]
                acc[d] = round(100 * float(np.mean([hit[y[k] == c].mean() for c in np.unique(y[k])])), 1)
            result[name][key] = acc
            if key in ('moved_identity', 'rebuilt'):
                acc = {}
                for d, y in sets.items():
                    k = np.isin(y, list(m.c))
                    hit = m.name_cone(f[d, 'test'])[k] == y[k]
                    acc[d] = round(100 * float(np.mean([hit[y[k] == c].mean() for c in np.unique(y[k])])), 1)
                result[name][key + '_angle'] = acc
        if name == 'all':
            memories = {k: m for k, (m, _) in rows.items() if k != 'old_detector'}
        logging.info(f'layers {name}: ' + '  '.join(f"{k} {v['hand']}/{v['core50']}" for k, v in result[name].items()))
    model, truth = YOLO(weights), {p: g for (p, _), g in zip(data.test, data.ground_truth)}
    for d in SETS[:2]:
        v = items[d, 'test']
        gt = [truth[p] for p, _ in v]
        classes = sorted({int(c) for g in gt for c in g[:, 0]})
        found = detector.predict(model, v, dict(image_size=640))
        if not NATIVE:
            result[f'detector_{d}'] = score([p[np.isin(p[:, 0], data.seen(1))] for p in found], gt, [classes])['mAP50']
        boxes = []
        for p in found:                                              # boxes without their class, at most 8 per image
            if len(p):
                t = torch.tensor(p).float()
                p = p[torchvision.ops.nms(t[:, 1:5], t[:, 5], .6).numpy()[:8]].reshape(-1, 6)
            boxes.append(p)
        f = cat(boxes_features(new, [(path, [(0, *q[1:5]) for q in p]) for (path, _), p in zip(v, boxes) if len(p)])[0]).double()
        r = dict(boxes=score([np.c_[np.zeros(len(p)), p[:, 1:]] for p in boxes], [np.c_[np.zeros(len(g)), g[:, 1:]] for g in gt], [[0]])['mAP50'])
        for key, m in memories.items():
            names, j, det = m.name(f), 0, []
            for p in boxes:
                det.append(np.c_[names[j:j + len(p)], p[:, 1:]].reshape(-1, 6))
                j += len(p)
            r[key] = score(det, gt, [classes])['mAP50']
        result[f'pipeline_{d}'] = r
        logging.info(f"{d}, 300 test images, mAP50: detector's own classes {result.get(f'detector_{d}')}; its boxes named by the cones: {r}")
    with open(OUT + '/result2.json', 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
