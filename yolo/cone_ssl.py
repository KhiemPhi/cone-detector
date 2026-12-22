"""Looking before labelling: a label-free stage that shapes the box features of YOLO26 before any detector is trained on them.

Images only (no boxes, no classes). Every image is seen twice (other colours, mirrored, other size); the same random box must have the
same box feature ([mean | max] of a 7 x 7 RoIAlign of layers LAYERS, as the cones use it) in both views and a different one from every
other box of the batch, also from the other boxes of its own image. A side task keeps every cell a sparse positive mix of a few shared
directions. Only the backbone (layers 0 to 8) is trained; the result is loaded into the detector before its first task.

python -m yolo.cone_ssl --init yolo26n-cls.pt --data data/yolo_protocols/core50_inc10 --tasks 1 --steps 3400 --out <file> [--device 0]
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

LAYERS, PARTS, PER_IMAGE = (4, 6, 8), (64, 64, 128), 8


class Images(torch.utils.data.Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from yolo.detector import letterbox
        torch.set_num_threads(1)
        x = letterbox(self.paths[i], self.size)[0]
        h, w = x.shape[1:]
        return F.pad(x, ((self.size - w) // 2, self.size - w - (self.size - w) // 2, (self.size - h) // 2, self.size - h - (self.size - h) // 2), value=114 / 255)


def backbone(model, x):
    out = {}
    for i, m in enumerate(model.model[:LAYERS[-1] + 1]):
        x = m(x)
        if i in LAYERS:
            out[i] = x
    return out


def box_features(maps, rois, width):
    out = []
    for i in LAYERS:
        r = torchvision.ops.roi_align(maps[i].float(), rois, 7, maps[i].shape[3] / width, 2, True)
        out += [r.mean((2, 3)), r.amax((2, 3))]
    return torch.cat(out, 1)


def colours(x):
    x = x * (.6 + .8 * torch.rand(len(x), 1, 1, 1, device=x.device)) * (.8 + .4 * torch.rand(len(x), 3, 1, 1, device=x.device))
    grey = torch.rand(len(x), 1, 1, 1, device=x.device) < .2
    return torch.where(grey, x.mean(1, keepdim=True).expand_as(x), x).clamp(0, 1)


def pretrain(init, paths, out, steps=3400, size=640, batch=32, workers=8, log=print, anchor=0., rate=5e-4, same_weight=1., jepa=0., momentum=.996, rebuild_weight=1., clip_weight=0., align=0., through=0.):
    from ultralytics.nn.tasks import DetectionModel
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DetectionModel(os.path.basename(init).replace('-cls.pt', '.yaml'), nc=1, verbose=False)
    model.load(torch.load(init, map_location='cpu', weights_only=False))
    model = model.to(dev).train()
    trained = [p for m in model.model[:LAYERS[-1] + 1] for p in m.parameters()]
    with torch.no_grad():
        dims = [v.shape[1] for v in backbone(model, torch.zeros(2, 3, 64, 64, device=dev)).values()]
    D = 2 * sum(dims)
    import copy
    start = copy.deepcopy(model).eval().requires_grad_(False) if anchor else None      # what the backbone saw at the start must stay readable
    readers = [torch.nn.Linear(d, d).to(dev) for d in dims]
    for r in readers:
        torch.nn.init.eye_(r.weight), torch.nn.init.zeros_(r.bias)
    project = torch.nn.Sequential(torch.nn.BatchNorm1d(D), torch.nn.Linear(D, 512), torch.nn.BatchNorm1d(512), torch.nn.ReLU(), torch.nn.Linear(512, 128)).to(dev)
    project_clip = torch.nn.Sequential(torch.nn.BatchNorm1d(D), torch.nn.Linear(D, 512), torch.nn.BatchNorm1d(512), torch.nn.ReLU(), torch.nn.Linear(512, 128)).to(dev)
    rays = [torch.nn.Parameter(.1 * torch.randn(p, d, device=dev)) for p, d in zip(PARTS, dims)]
    thr = [torch.nn.Parameter(torch.full((p,), .1, device=dev)) for p in PARTS]
    frame = [None] * len(dims)
    JEPA_LAYERS = (6, 8)
    slow = copy.deepcopy(model).eval().requires_grad_(False) if jepa or align or through else None

    class Through(torch.nn.Module):
        """from the cells of an object in one frame (partly hidden) and the time between, the slow copy's cells of the same object in another frame"""

        def __init__(self, d, width=256):
            super().__init__()
            self.enter, self.place, self.time = torch.nn.Linear(d, width), torch.nn.Parameter(.02 * torch.randn(49, width)), torch.nn.Embedding(61, width)
            self.body = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(width, 4, 4 * width, 0., batch_first=True, norm_first=True), 3)
            self.leave = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, d))

        def forward(self, cells, dt):
            h = torch.cat([self.time(dt)[:, None], self.enter(cells) + self.place], 1)
            return self.leave(self.body(h)[:, 1:])
    TL = (6, 8)
    foresee2 = Through(sum(d for l, d in zip(LAYERS, dims) if l in TL)).to(dev) if through else None
    foresee = torch.nn.Sequential(torch.nn.BatchNorm1d(D), torch.nn.Linear(D, 1024), torch.nn.BatchNorm1d(1024), torch.nn.ReLU(), torch.nn.Linear(1024, D)).to(dev)       # a slow average of the backbone sees the whole image
    predictors = [torch.nn.Sequential(torch.nn.Conv2d(d, d, 3, padding=1), torch.nn.BatchNorm2d(d), torch.nn.SiLU(), torch.nn.Conv2d(d, d, 3, padding=1), torch.nn.BatchNorm2d(d), torch.nn.SiLU(),
                                      torch.nn.Conv2d(d, d, 1)).to(dev) for d in dims[1:]] if jepa else []
    opt = torch.optim.AdamW([dict(params=trained, lr=rate), dict(params=list(project.parameters()) + list(project_clip.parameters()) + list(foresee.parameters()) + (list(foresee2.parameters()) if through else []) + rays + thr + [p for r in readers for p in r.parameters()] + [p for r in predictors for p in r.parameters()], lr=1e-3)], weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [rate, 1e-3], total_steps=steps, pct_start=.05)
    scaler = torch.amp.GradScaler(dev, enabled=dev == 'cuda')
    loader = torch.utils.data.DataLoader(Images(paths, size), batch, shuffle=True, num_workers=workers, drop_last=True, persistent_workers=workers > 0)
    if clip_weight or align or through:                           # every batch comes from ONE session: the same background, light and hand for all its clips
        import re
        key = [re.search(r'C_(\d+)_(\d+)_', os.path.basename(q)).groups() for q in paths]
        clip_of = torch.tensor([int(a_) * 1000 + int(b_) for a_, b_ in key])
        frame_of = torch.tensor([int(re.search(r'C_\d+_\d+_(\d+)', os.path.basename(q)).group(1)) for q in paths])
        sessions = {}
        for i, (a_, b_) in enumerate(key):
            sessions.setdefault(a_, {}).setdefault(b_, []).append(i)

        class OneSession(torch.utils.data.Sampler):
            def __iter__(self):
                rng = np.random.default_rng()
                names = list(sessions)
                sizes = np.array([sum(len(v) for v in sessions[k].values()) for k in names], float)
                for _ in range(len(self)):
                    clips = sessions[names[rng.choice(len(names), p=sizes / sizes.sum())]]
                    chosen = rng.choice(list(clips), min(len(clips), 8), replace=False)
                    per = batch // len(chosen)
                    yield [int(i) for c_ in chosen for i in rng.choice(clips[c_], per, replace=len(clips[c_]) < per)]

            def __len__(self):
                return max(1, len(paths) // batch)

        class Indexed(Images):
            def __getitem__(self, i):
                return super().__getitem__(i), i
        loader = torch.utils.data.DataLoader(Indexed(paths, size), batch_sampler=OneSession(), num_workers=workers, persistent_workers=workers > 0)
        log(f'{len(sessions)} sessions, {sum(len(v) for v in sessions.values())} clips; clips per session {sorted(len(v) for v in sessions.values())}')
    step, logs = 0, []
    while step < steps:
        for x in loader:
            which = None
            if clip_weight or align or through:
                frames = frame_of[x[1]].to(dev)
                x, which = x[0], clip_of[x[1]].to(dev)
            x = x.to(dev)
            n = len(x)
            wh = .15 + .45 * torch.rand(n * PER_IMAGE, 2, device=dev)
            c = wh / 2 + torch.rand(n * PER_IMAGE, 2, device=dev) * (1 - wh)
            b = torch.cat([c - wh / 2, c + wh / 2], 1)
            j = torch.arange(n, device=dev).repeat_interleave(PER_IMAGE)[:, None].float()
            s = [.5, .75, 1.][np.random.randint(3)]
            second = colours(F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False) if s != 1 else x).flip(3)
            mirrored = torch.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], 1)
            first = colours(x)
            with torch.autocast(dev, enabled=dev == 'cuda'):
                m1 = backbone(model, first)
                if start is not None:
                    with torch.no_grad():
                        m0 = backbone(start, first)
                m2 = backbone(model, second)
            with torch.autocast(dev, enabled=False):
                f1 = box_features(m1, torch.cat([j, b * size], 1), size)
                f2 = box_features(m2, torch.cat([j, mirrored * second.shape[3]], 1), second.shape[3])
                z1, z2 = F.normalize(project(f1), dim=1), F.normalize(project(f2), dim=1)
                logits, target = z1 @ z2.T / .1, torch.arange(len(z1), device=dev)
                same = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                rebuild = 0.
                for i, l in enumerate(LAYERS):
                    g = torchvision.ops.roi_align(m1[l].float(), torch.cat([j, b * size], 1), 7, m1[l].shape[3] / size, 2, True)
                    v = g.permute(0, 2, 3, 1).reshape(-1, g.shape[1])
                    v = v[torch.randint(len(v), (4096,), device=dev)]
                    with torch.no_grad():
                        centre, scale = v.mean(0), v.std(0).clamp(min=1e-4) * v.shape[1] ** .5
                        if frame[i] is None:
                            frame[i] = [centre, scale]
                            rays[i].copy_(((v - centre) / scale)[torch.randint(len(v), (len(rays[i]),), device=dev)])
                        frame[i] = [.99 * frame[i][0] + .01 * centre, .99 * frame[i][1] + .01 * scale]
                    z = (v - frame[i][0]) / frame[i][1]
                    R = F.normalize(rays[i], dim=1)
                    a = F.relu(F.normalize(z, dim=1) @ R.T - thr[i]) * z.norm(dim=1, keepdim=True)
                    rebuild = rebuild + ((a @ R - z).pow(2).sum(1).mean() / z.pow(2).sum(1).mean().clamp(min=1e-6) + .02 * a.sum(1).mean() / z.norm(dim=1).mean().clamp(min=1e-6)) / len(LAYERS)
                held = 0.
                if start is not None:
                    for i, r in zip(LAYERS, readers):
                        at = torch.randint(m1[i].shape[0] * m1[i].shape[2] * m1[i].shape[3], (4096,), device=dev)
                        u, v = (m.float().permute(0, 2, 3, 1).reshape(-1, m.shape[1])[at] for m in (m1[i], m0[i]))
                        held = held + ((r(u) - v).pow(2).mean(0) / v.var(0).clamp(min=1e-4)).mean() / len(LAYERS)
                loss = same_weight * same + rebuild_weight * rebuild + anchor * held
                clip = 0.
                if which is not None and clip_weight:                 # the object region of a frame matches the other frames of its clip, against the other clips of the session
                    jit = (torch.rand(n, 4, device=dev) - .5) * .1
                    central = (torch.tensor([.15, .13, .85, .87], device=dev) + jit) * size
                    zc = F.normalize(project_clip(box_features(m1, torch.cat([torch.arange(n, device=dev)[:, None].float(), central], 1), size)), dim=1)
                    lg = (zc @ zc.T / .1).masked_fill(torch.eye(n, device=dev, dtype=torch.bool), -1e4)
                    pos = (which[:, None] == which[None]) & ~torch.eye(n, device=dev, dtype=torch.bool)
                    clip = -(torch.log_softmax(lg, 1) * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()
                    right = float((which[lg.argmax(1)] == which).float().mean())
                    loss = loss + clip_weight * clip
                if which is not None and align:                       # teacher and student: from one frame, the slow copy's feature of the same object in its other frames
                    jit = (torch.rand(n, 4, device=dev) - .5) * .1
                    central = torch.cat([torch.arange(n, device=dev)[:, None].float(), (torch.tensor([.15, .13, .85, .87], device=dev) + jit) * size], 1)
                    with torch.no_grad(), torch.autocast(dev, enabled=dev == 'cuda'):
                        other = backbone(slow, colours(x))
                    with torch.no_grad():
                        t = box_features(other, central, size)
                        t = (t - t.mean(0)) / t.std(0).clamp(min=1e-4)                   # minus the session: background, light and hand are in the average
                        pos = ((which[:, None] == which[None]) & ~torch.eye(n, device=dev, dtype=torch.bool)).float()
                        goal = (pos @ t) / pos.sum(1, keepdim=True).clamp(min=1)         # the same object in its other frames
                    guess = foresee(box_features(m1, central, size))
                    clip = (1 - F.cosine_similarity(guess, goal, dim=1)).mean()
                    right = float((which[(F.normalize(guess, dim=1) @ F.normalize(t, dim=1).T).masked_fill(torch.eye(n, device=dev, dtype=torch.bool), -1e4).argmax(1)] == which).float().mean())
                    loss = loss + align * clip
            hidden = 0.
            if through:                                               # JEPA through time: another frame of the same clip is the hidden thing
                grid_cells = lambda maps, rois, width: torch.cat([torchvision.ops.roi_align(maps[l].float(), rois, 7, maps[l].shape[3] / width, 2, True) for l in TL], 1).flatten(2).transpose(1, 2)
                jit = (torch.rand(n, 4, device=dev) - .5) * .06
                central = torch.cat([torch.arange(n, device=dev)[:, None].float(), (torch.tensor([.15, .13, .85, .87], device=dev) + jit) * size], 1)
                pos = ((which[:, None] == which[None]) & ~torch.eye(n, device=dev, dtype=torch.bool)).float()
                has = pos.sum(1) > 0
                partner = torch.multinomial(pos + (~has)[:, None].float(), 1)[:, 0]
                masked = first.clone()
                for q in range(n):                                    # two blocks of the student's frame are greyed out as well
                    for _ in range(2):
                        h_, w_ = np.random.randint(96, 224, 2)
                        r_, c_ = np.random.randint(0, size - h_), np.random.randint(0, size - w_)
                        masked[q, :, r_:r_ + h_, c_:c_ + w_] = 114 / 255
                with torch.autocast(dev, enabled=dev == 'cuda'):
                    seen = backbone(model, masked)
                    with torch.no_grad():
                        whole = backbone(slow, colours(x))
                with torch.autocast(dev, enabled=False):
                    with torch.no_grad():
                        t = grid_cells(whole, central, size)                                   # (n, 49, d)
                        t = (t - t.mean((0, 1))) / t.std((0, 1)).clamp(min=1e-4)                 # minus the session: its background, light and hand
                        goal = t[partner]
                        dt = ((frames[partner] - frames) // 10).clamp(-30, 30) + 30
                    guess = foresee2(grid_cells(seen, central, size), dt)
                    hidden = (F.smooth_l1_loss(guess, goal, reduction='none').mean((1, 2)) * has).sum() / has.sum().clamp(min=1)
                    if not clip_weight and not align:
                        with torch.no_grad():
                            a_, b_ = F.normalize(guess.mean(1), dim=1), F.normalize(t.mean(1), dim=1)
                            right = float((which[(a_ @ b_.T).masked_fill(torch.eye(n, device=dev, dtype=torch.bool), -1e4).argmax(1)] == which).float().mean())
                loss = loss + through * hidden
            if jepa:                                                  # blocks of the image are greyed out; their features, as the slow average has them, are predicted
                grid = size // 32
                mask = torch.zeros(n, 1, grid, grid, device=dev, dtype=torch.bool)
                for q in range(n):
                    for _ in range(4):
                        h, w = np.random.randint(3, 8, 2)
                        r, c = np.random.randint(0, grid - h + 1), np.random.randint(0, grid - w + 1)
                        mask[q, :, r:r + h, c:c + w] = True
                big = F.interpolate(mask.float(), size=x.shape[2:], mode='nearest').bool()
                with torch.autocast(dev, enabled=dev == 'cuda'):
                    seen = backbone(model, torch.where(big, torch.full_like(first, 114 / 255), first))
                    with torch.no_grad():
                        whole = backbone(slow, first)
                with torch.autocast(dev, enabled=False):
                    for l, pred in zip(JEPA_LAYERS, predictors):
                        t = whole[l].float()
                        t = (t - t.mean((0, 2, 3), keepdim=True)) / t.std((0, 2, 3), keepdim=True).clamp(min=1e-4)
                        mk = F.interpolate(mask.float(), size=t.shape[2:], mode='nearest').bool().expand_as(t)
                        hidden = hidden + F.smooth_l1_loss(pred(seen[l].float())[mk], t[mk]) / len(JEPA_LAYERS)
                loss = loss + jepa * hidden
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt), scaler.update(), sched.step()
            if jepa or align or through:
                with torch.no_grad():
                    for a_, b_ in zip(slow.model[:LAYERS[-1] + 1].state_dict().values(), model.model[:LAYERS[-1] + 1].state_dict().values()):
                        a_.mul_(momentum).add_((1 - momentum) * b_.detach()) if a_.dtype.is_floating_point else a_.copy_(b_)
            logs.append([float(same), float(rebuild), float((logits.argmax(1) == target).float().mean()), float(held), float(hidden), float(clip), right if which is not None else 0.])
            step += 1
            if step % 200 == 0 or step == steps:
                log('  looking, step %d of %d: same box %.3f, rebuild %.3f, box found again %.1f%%, start not readable %.3f, hidden %.3f, clip %.3f, nearest frame from the same clip %.1f%%' % (step, steps, *np.mean(logs, 0)[:2], 100 * np.mean(logs, 0)[2], *np.mean(logs, 0)[3:6], 100 * np.mean(logs, 0)[6]), flush=True)
                logs.clear()
            if step >= steps:
                break
    torch.save(dict(model=model.cpu().eval().state_dict()), out)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--init', default='yolo26n-cls.pt'), p.add_argument('--data'), p.add_argument('--tasks', type=int, default=1), p.add_argument('--steps', type=int, default=3400)
    p.add_argument('--out'), p.add_argument('--device', default='0'), p.add_argument('--batch', type=int, default=32)
    p.add_argument('--dataset', default='core50'), p.add_argument('--split', default='inc10'), p.add_argument('--workers', type=int, default=8), p.add_argument('--anchor', type=float, default=0.), p.add_argument('--rate', type=float, default=5e-4), p.add_argument('--same', type=float, default=1.), p.add_argument('--jepa', type=float, default=0.), p.add_argument('--momentum', type=float, default=.996), p.add_argument('--rebuild', type=float, default=1.), p.add_argument('--clips', type=float, default=0.), p.add_argument('--align', type=float, default=0.), p.add_argument('--through', type=float, default=0.)
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device
    import json
    from yolo.data import DataManager
    data = DataManager(dict(data_path=a.data, dataset=a.dataset, split=a.split))
    paths = [x[0] for t in range(a.tasks) for x in data.task_images(t)[0]]
    print(len(paths), 'images of', a.tasks, 'task(s), no labels read')
    pretrain(a.init, paths, a.out, a.steps, batch=a.batch, workers=a.workers, anchor=a.anchor, rate=a.rate, same_weight=a.same, jepa=a.jepa, momentum=a.momentum, rebuild_weight=a.rebuild, clip_weight=a.clips, align=a.align, through=a.through)
