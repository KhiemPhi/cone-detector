"""Pre-training for box features that hold up in clutter and tell look-alikes apart. No class names are read.

What is used: frames, one box per object, and which recording a frame comes from (one object is shown per recording).

Every step takes objects of ONE condition (a session of CORe50, the videos of one setting of the instruments), so that everything in
the batch shares background, light and hand and only the objects differ:
  student   sees a COMPOSED image: the object cut out and pasted on the frame of another object, at another size and place, with pieces
            of other objects pasted against and partly over it (clutter, partial occlusion, a new background)
  teacher   a slow copy of the student (EMA) sees ANOTHER clean frame of the same recording
  clutter   a linear predictor on the student's box feature must give the teacher's box feature: the feature of an object may not
            depend on what stands next to it, on what covers part of it, or on the frame
  alike     among the teacher features of all objects of the batch the student's must be closest to its own object's; the other
            objects of the same condition are the wrong answers, and the more a wrong answer resembles the object (to the teacher)
            the more it counts: look-alikes have to come apart
  anchor    the features of the backbone as it started stay linearly readable (as in yolo/cone_native.py); nothing collapses
Only the backbone (layers 0 to 8) is trained; the result is loaded into the detector with "ssl_init".

python -u -m yolo.clutter --data core50:data/yolo_protocols/core50_inc10:inc10 [more] --steps 3000 --out logs/ssl/<name>.pt --device 0
"""
import argparse
import copy
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

from yolo.cone_ssl import LAYERS, backbone, box_features, colours


def recording(path, box_index=0):
    """(condition, recording) of a frame from its file name; frames without that structure are their own recording"""
    name = os.path.basename(path)
    m = re.search(r'C_(\d+)_(\d+)_\d+\.', name)                    # CORe50: session, object
    if m:
        return 'core50_' + m.group(1), f'core50_{m.group(1)}_{m.group(2)}'
    m = re.search(r'__color_(.+)_(\d+)_\d+\.', name)               # instruments: <recording name>_<video>_<frame>
    if m and 'lab_' not in name:
        return 'video_' + m.group(2), f'{m.group(1)}_{m.group(2)}'
    m = re.search(r'__color_(\d{6}_\d{6})\.', name)                # GraspClutter6D: a scene from one view; every box is an object of its own
    if m:
        return 'gc6d_' + name, f'{name}_{box_index}'
    return 'other', f'{name}_{box_index}'


class Objects(torch.utils.data.Dataset):
    """rows (path, box) -> square letterboxed image (size x size), box in its pixels"""

    def __init__(self, rows, size):
        self.rows, self.size = rows, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from yolo.detector import letterbox
        torch.set_num_threads(1)
        path, box = self.rows[i]
        x, (w, h, px, py) = letterbox(path, self.size)
        H, W = x.shape[1:]
        ox, oy = (self.size - W) // 2, (self.size - H) // 2
        x = F.pad(x, (ox, self.size - W - ox, oy, self.size - H - oy), value=114 / 255)
        b = torch.tensor(box, dtype=torch.float32) * torch.tensor([w, h, w, h]) + torch.tensor([px + ox, py + oy, px + ox, py + oy])
        return x, b.clamp(0, self.size - 1)


def crop(x, b, w, h):
    x1, y1, x2, y2 = [int(v) for v in b]
    return F.interpolate(x[None, :, y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)], size=(max(int(h), 2), max(int(w), 2)), mode='bilinear', align_corners=False)[0]


def paste(canvas, piece, x, y):
    """piece onto canvas with its top-left corner at (x, y), cut at the border"""
    S, (h, w) = canvas.shape[1], piece.shape[1:]
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, S), min(y + h, S)
    if x1 > x0 and y1 > y0:
        canvas[:, y0:y1, x0:x1] = piece[:, y0 - y:y1 - y, x0 - x:x1 - x]


def compose(x, boxes, gen, distractors=3, move=.7, cover=.3):
    """x (B, 3, S, S), boxes (B, 4) pixels -> composed images and the boxes of the objects in them.
    With probability `move` object i goes on the frame of another object (other size and place); then up to `distractors` pieces of
    other objects are pasted against one of its sides, reaching at most `cover` of its width or height into it."""
    B, S = len(x), x.shape[2]
    r = lambda: float(torch.rand((), generator=gen))
    pick = lambda: int(torch.randint(B, (), generator=gen))
    out, new = x.clone(), boxes.clone()
    for i in range(B):
        w, h = float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])
        if B > 1 and r() < move:
            j = (i + 1 + int(torch.randint(B - 1, (), generator=gen))) % B
            out[i] = x[j]
            s = .5 + .7 * r()
            s = min(s, .9 * S / max(w, h, 1.))
            pw, ph = max(w * s, 8.), max(h * s, 8.)
            px, py = r() * (S - pw), r() * (S - ph)
            paste(out[i], crop(x[i], boxes[i], pw, ph), px, py)
            new[i] = torch.tensor([px, py, px + int(pw), py + int(ph)], device=x.device)
        bx1, by1, bx2, by2 = [float(v) for v in new[i]]
        bw, bh = bx2 - bx1, by2 - by1
        for _ in range(int(torch.randint(distractors + 1, (), generator=gen)) if B > 1 else 0):
            j = (i + 1 + int(torch.randint(B - 1, (), generator=gen))) % B
            jw, jh = float(boxes[j, 2] - boxes[j, 0]), float(boxes[j, 3] - boxes[j, 1])
            s = (.5 + .5 * r()) * max(bw, bh) / max(jw, jh, 1.)
            dw, dh = max(jw * s, 8.), max(jh * s, 8.)
            side, depth = int(torch.randint(4, (), generator=gen)), cover * r()
            if side == 0:
                dx, dy = bx1 - dw + depth * bw, by1 + (r() - .5) * bh
            elif side == 1:
                dx, dy = bx2 - depth * bw, by1 + (r() - .5) * bh
            elif side == 2:
                dx, dy = bx1 + (r() - .5) * bw, by1 - dh + depth * bh
            else:
                dx, dy = bx1 + (r() - .5) * bw, by2 - depth * bh
            paste(out[i], crop(x[j], boxes[j], dw, dh), dx, dy)
    return out, new


def zoomed(x, boxes, out, margin=1.15):
    """every object cut out with a little room around it and enlarged to out x out -> images and the boxes of the objects in them"""
    from torchvision.ops import roi_align
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    side, cx, cy = margin * torch.maximum(w, h).clamp(min=8.), (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    r = torch.stack([torch.arange(len(x), device=x.device).float(), cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], 1)
    k = out / side
    return roi_align(x, r, (out, out), sampling_ratio=2, aligned=True), torch.stack([out / 2 - w * k / 2, out / 2 - h * k / 2, out / 2 + w * k / 2, out / 2 + h * k / 2], 1)


def tip_windows(boxes, hands, valid, gen, size=640.):
    """boxes (B, 4) pixels of the frame, hands (B, 1, m, m) hand masks of the frame, valid (B,) -> one window per object (B, 4): a square
    of half the long side of the box, at the end of the box FARTHEST from the hand and (nearly) free of hand: where the tips are when the
    hand holds the handle. Without a hand mask: a random end or corner of the box."""
    out, S = [], size / hands.shape[-1]
    for b, m, ok in zip(boxes.tolist(), hands.cpu(), valid.tolist()):
        w, h = b[2] - b[0], b[3] - b[1]
        side = max(.5 * max(w, h), 16.)
        xs = [b[0] + side / 2, b[2] - side / 2] if w > 1.5 * side else [(b[0] + b[2]) / 2]
        ys = [b[1] + side / 2, b[3] - side / 2] if h > 1.5 * side else [(b[1] + b[3]) / 2]
        if w > 1.5 * side and h > 1.5 * side:                      # a box about square: the object lies across it, its ends in the corners
            centres = [(x, y) for x in xs for y in ys]
        else:
            centres = [(x, y) for x in xs for y in ys]
        yy, xx = torch.nonzero(m[0] > .5, as_tuple=True)
        if ok and len(xx) and len(centres) > 1:
            hx, hy = float(xx.float().mean()) * S, float(yy.float().mean()) * S
            share = [float(m[0, int(max(y - side / 2, 0) / S):int((y + side / 2) / S) + 1, int(max(x - side / 2, 0) / S):int((x + side / 2) / S) + 1].mean()) for x, y in centres]
            free = [k for k in range(len(centres)) if share[k] < .15] or [int(np.argmin(share))]
            x, y = centres[max(free, key=lambda k: (centres[k][0] - hx) ** 2 + (centres[k][1] - hy) ** 2)]
        else:
            x, y = centres[int(torch.randint(len(centres), (), generator=gen))]
        out.append([x - side / 2, y - side / 2, x + side / 2, y + side / 2])
    return torch.tensor(out, device=boxes.device)


def free_features(maps, rois, width, hands):
    """box features as yolo.cone_ssl.box_features, but the cells on the hand do not count. hands (B, 1, width, width)"""
    from torchvision.ops import roi_align
    w = 1 - roi_align(hands.float(), rois, 7, 1., 2, True)
    none = (w > .5).flatten(1).sum(1) < 3                         # nearly all hand: count everything
    w = torch.where(none[:, None, None, None], torch.ones_like(w), w)
    out = []
    for i in LAYERS:
        r = roi_align(maps[i].float(), rois, 7, maps[i].shape[3] / width, 2, True)
        out += [(r * w).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-3), r.masked_fill(w < .5, -1e4).amax((2, 3))]
    return torch.cat(out, 1)


def rows_of(data, tasks=None):
    """every labelled box of the training images as (path, box); the class is dropped"""
    return [(p, tuple(b[1:])) for t in range(data.nb_tasks if tasks is None else tasks) for p, boxes in data.task_images(t)[0] for b in boxes]


def pretrain(init, rows, out, steps=3000, size=640, batch=32, workers=8, log=print, rate=1e-4, momentum=.999, clutter=1., alike=1., anchor=5., hard=2., distractors=3, teacher='slow', frames='other', zoom=0, nearest=0, tau=.1, masks=None, tips=0, hand=0.):
    """teacher 'slow': a slow copy of the student; 'start': the backbone as it started, never changed (the student then learns to give in
    clutter what the starting backbone gives on the clean image). frames 'other': the teacher sees another frame of the recording; 'same'.
    zoom (pixels, 0: off): the teacher sees the object ENLARGED to zoom x zoom, where the small details that tell look-alikes apart are
    plain; the student has to find the object among its look-alikes at the size it has in the frame, and also enlarged (so that what the
    enlarged view shows gets learned at all). nearest (0: all): only the `nearest` objects the teacher finds most similar are wrong answers.
    masks: file of hand masks (scripts/hand_masks.py). With it the teacher's feature of an object leaves out the cells on the hand: the
    student, whose feature is the plain one, has to tell objects apart by the object and not by the hand and its grip.
    tips (pixels, 0: off): the end of the box away from the hand, enlarged to tips x tips (tip_windows). Two more questions are asked:
    from its tip alone, which object is it (student sees the tip, answers are the teacher's whole objects); and from the whole object in
    the composed frame, which tip is its own (answers are the teacher's tips): the feature of the box has to carry the tip.
    hand (weight): from the student's maps of the enlarged view a linear reader gives where the hand is: the backbone knows hands."""
    from ultralytics.nn.tasks import DetectionModel
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DetectionModel(os.path.basename(init).replace('-cls.pt', '.yaml'), nc=1, verbose=False)
    model.load(torch.load(init, map_location='cpu', weights_only=False))
    model = model.to(dev).train()
    for m in model.modules():                                     # batch norm keeps its statistics: a batch here is one condition (for GraspClutter6D
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):  # one image), whose statistics are not those of ordinary images
            m.eval()
    trained = [p for m in model.model[:LAYERS[-1] + 1] for p in m.parameters()]
    with torch.no_grad():
        dims = [v.shape[1] for v in backbone(model, torch.zeros(2, 3, 64, 64, device=dev)).values()]
    D = 2 * sum(dims)
    start, slow = (copy.deepcopy(model).eval().requires_grad_(False) for _ in range(2))
    readers = [torch.nn.Conv2d(d, d, 1).to(dev) for d in dims]
    predictor = torch.nn.Linear(D, D).to(dev)
    for m in (*readers, predictor):
        torch.nn.init.zeros_(m.bias)
        with torch.no_grad():
            m.weight.copy_(torch.eye(m.weight.shape[0], device=dev).view_as(m.weight))
    hand_readers = [torch.nn.Conv2d(d, 1, 1).to(dev) for d in dims]
    project_tip = torch.nn.Sequential(torch.nn.BatchNorm1d(D), torch.nn.Linear(D, 512), torch.nn.BatchNorm1d(512), torch.nn.ReLU(), torch.nn.Linear(512, 128)).to(dev)
    project = torch.nn.Sequential(torch.nn.BatchNorm1d(D), torch.nn.Linear(D, 512), torch.nn.BatchNorm1d(512), torch.nn.ReLU(), torch.nn.Linear(512, 128)).to(dev)
    heads = [p for m in (*readers, predictor, project, project_tip, *hand_readers) for p in m.parameters()]
    opt = torch.optim.AdamW([dict(params=trained, lr=rate), dict(params=heads, lr=1e-3)], weight_decay=0.)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [rate, 1e-3], total_steps=steps, pct_start=.05)
    scaler = torch.amp.GradScaler(dev, enabled=dev == 'cuda')

    groups = {}
    for i, (p, _) in enumerate(rows):
        c, r = recording(p, i)
        groups.setdefault(c, {}).setdefault(r, []).append(i)
    kinds = {}                                                    # conditions by dataset: every dataset is drawn equally often
    for c in groups:
        kinds.setdefault(c.split('_')[0], []).append(c)
    log(f'{len(rows)} boxes; ' + ', '.join(f'{k}: {len(v)} conditions, {sum(len(groups[c]) for c in v)} recordings' for k, v in sorted(kinds.items())))
    rec_of = {}
    for c, v in groups.items():
        for k, (r, idx) in enumerate(v.items()):
            for i in idx:
                rec_of[i] = (c, r)
    codes = {k: n for n, k in enumerate(sorted(set(rec_of.values())))}

    class OneCondition(torch.utils.data.Sampler):
        """a batch: `batch` recordings of one condition, two frames of each (student frame, teacher frame)"""
        def __iter__(self):
            rng, sets = np.random.default_rng(), list(kinds)
            for _ in range(len(self)):
                names = kinds[sets[rng.integers(len(sets))]]
                recs = groups[names[rng.integers(len(names))]]
                chosen = rng.choice(list(recs), batch, replace=len(recs) < batch)
                first = [int(rng.choice(recs[r])) for r in chosen]
                yield first + [int(rng.choice(recs[r])) for r in chosen]

        def __len__(self):
            return steps

    hands = dict(np.load(masks)) if masks else {}
    log(f'{len(hands)} frames with a hand mask')

    class Indexed(Objects):
        def __getitem__(self, i):
            m = hands.get(os.path.basename(self.rows[i][0]))
            return (*super().__getitem__(i), codes[rec_of[i]], torch.zeros(1, 160, 160) if m is None else torch.from_numpy(m)[None].float(), m is not None)
    loader = torch.utils.data.DataLoader(Indexed(rows, size), batch_sampler=OneCondition(), num_workers=workers, persistent_workers=workers > 0)
    gen = torch.Generator().manual_seed(0)
    def err(a, b):                                                # squared error per channel over the channel's variance; channels that hardly vary do not blow up
        v = b.detach().var(0)
        return ((a - b).pow(2).mean(0) / v.clamp(min=.1 * float(v.mean()) + 1e-8)).mean()
    rois = lambda b: torch.cat([torch.arange(len(b), device=b.device)[:, None].float(), b], 1)
    step, logs = 0, []
    from torchvision.ops import roi_align
    full = lambda n, side: torch.tensor([[0., 0., side, side]], device=dev).repeat(n, 1)
    for x, b, rec, hm, ok in loader:
        x, b, rec, hm, ok = x.to(dev), b.to(dev), rec.to(dev), hm.to(dev), ok.to(dev)
        (xa, xb), (ba, bb), rec, (ha, hb), (oka, okb) = x.chunk(2), b.chunk(2), rec[:batch], hm.chunk(2), ok.chunk(2)
        with torch.no_grad():
            composed, bc = compose(xa, ba, gen, distractors)
            composed = colours(composed)
            flip = torch.rand(batch, device=dev) < .5
            composed = torch.where(flip[:, None, None, None], composed.flip(3), composed)
            bc = torch.where(flip[:, None], torch.stack([size - bc[:, 2], bc[:, 1], size - bc[:, 0], bc[:, 3]], 1), bc)
            with torch.autocast(dev, enabled=dev == 'cuda'):
                xt, bt, ht, okt = (xa, ba, ha, oka) if frames == 'same' else (xb, bb, hb, okb)
                if tips:
                    wa, wt = tip_windows(ba, ha, oka, gen, size), tip_windows(bt, ht, okt, gen, size)
                    tip_a, tip_t = colours(roi_align(xa, rois(wa), tips, 1., 2, True)), roi_align(xt, rois(wt), tips, 1., 2, True)
                ht, hz = (F.interpolate(h, size=size, mode='nearest') for h in (ht, ha))
                if zoom:
                    xt, bt_ = zoomed(torch.cat([xt, ht], 1), bt, zoom)
                    xt, ht, bt = xt[:, :3], xt[:, 3:], bt_
                    xz, bz = zoomed(torch.cat([xa, hz], 1), ba, zoom)
                    xz, hz = colours(xz[:, :3]), xz[:, 3:]
                teach = start if teacher == 'start' else slow
                t = (free_features(backbone(teach, xt), rois(bt), zoom or size, ht) if masks else box_features(backbone(teach, xt), rois(bt), zoom or size)).float()
                if tips:
                    t_tip = box_features(backbone(teach, tip_t), rois(full(batch, tips)), tips).float()
                first = backbone(start, composed)
        with torch.autocast(dev, enabled=dev == 'cuda'):
            maps = backbone(model, composed)
            s = box_features(maps, rois(bc), size).float()
            l_hand = torch.zeros((), device=dev)
            if zoom:
                zmaps = backbone(model, xz)
                s = torch.cat([s, box_features(zmaps, rois(bz), zoom).float()])
                if hand and bool(oka.any()):                         # where is the hand, read linearly from the maps of the enlarged view
                    l_hand = sum(F.binary_cross_entropy_with_logits(r(zmaps[i].float())[oka], F.adaptive_avg_pool2d(hz, zmaps[i].shape[2:])[oka].clamp(0, 1)) for r, i in zip(hand_readers, LAYERS)) / len(LAYERS)
            if tips:
                s_tip = box_features(backbone(model, tip_a), rois(full(batch, tips)), tips).float()
        with torch.autocast(dev, enabled=False):
            eye = torch.eye(batch, dtype=torch.bool, device=dev)
            same = (rec[:, None] == rec[None]) & ~eye                                               # the same recording twice in the batch: not a wrong answer
            tn = F.normalize(t - t.mean(0), dim=1)
            like = (tn @ tn.T).masked_fill(eye | same, -2.)
            weight = (hard * like).masked_fill(eye | same, 0.)                                       # wrong answers that resemble the object count more
            if nearest and batch > nearest + 1:
                same = same | (like < like.topk(nearest, 1).values[:, -1:]) & ~eye                   # only the look-alikes are wrong answers
            zt, l_clutter, l_alike = F.normalize(project(t).detach(), dim=1), 0., 0.
            for part in s.split(batch):                                                              # the object in the composed frame; the object enlarged
                l_clutter = l_clutter + err(predictor(part), t) / (len(s) // batch)
                logits = (F.normalize(project(part), dim=1) @ zt.T / tau + weight).masked_fill(same, -1e4)
                l_alike = l_alike + F.cross_entropy(logits, torch.arange(batch, device=dev)) / (len(s) // batch)
            tip_found = 0.
            if tips:
                n = len(s) // batch
                a_ = (F.normalize(project_tip(s_tip), dim=1) @ zt.T / tau + weight).masked_fill(same, -1e4)                                  # from the tip: which object
                b_ = (F.normalize(project(s[:batch]), dim=1) @ F.normalize(project_tip(t_tip).detach(), dim=1).T / tau + weight).masked_fill(same, -1e4)   # from the object: which tip
                l_alike = (n * l_alike + F.cross_entropy(a_, torch.arange(batch, device=dev)) + F.cross_entropy(b_, torch.arange(batch, device=dev))) / (n + 2)
                tip_found = float(((a_ - weight).argmax(1) == torch.arange(batch, device=dev)).float().mean())
            logits = (F.normalize(project(s[:batch]), dim=1) @ zt.T).masked_fill(same, -1e4)         # for the log: the object in the composed frame
            l_anchor = sum(err(r(maps[i].float()).flatten(2).transpose(1, 2).flatten(0, 1), first[i].float().flatten(2).transpose(1, 2).flatten(0, 1)) for r, i in zip(readers, LAYERS)) / len(LAYERS)
            loss = clutter * l_clutter + alike * l_alike + anchor * l_anchor + hand * l_hand
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt), scaler.update(), sched.step()
        with torch.no_grad():
            for a_, b_ in zip(slow.model[:LAYERS[-1] + 1].state_dict().values(), model.model[:LAYERS[-1] + 1].state_dict().values()):
                a_.mul_(momentum).add_((1 - momentum) * b_.detach()) if a_.dtype.is_floating_point else a_.copy_(b_)
        logs.append([float(l_clutter), float(l_alike), float((logits.argmax(1) == torch.arange(batch, device=dev)).float().mean()), float(l_anchor), tip_found, float(l_hand)])
        step += 1
        if step % 100 == 0 or step == steps:
            log('  step %d of %d: clutter %.3f, alike %.3f, own object found %.1f %%, start not readable %.3f, object found from its tip %.1f %%, hand not read %.3f' % (step, steps, *np.mean(logs, 0)[:2], 100 * np.mean(logs, 0)[2], np.mean(logs, 0)[3], 100 * np.mean(logs, 0)[4], np.mean(logs, 0)[5]))
            logs.clear()
        if step >= steps:
            break
    torch.save(dict(model=model.cpu().eval().state_dict()), out)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--init', default='yolo26n-cls.pt'), p.add_argument('--data', nargs='+', help='dataset:path:split[:tasks]'), p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--out'), p.add_argument('--device', default='0'), p.add_argument('--batch', type=int, default=32), p.add_argument('--workers', type=int, default=8)
    p.add_argument('--rate', type=float, default=1e-4), p.add_argument('--momentum', type=float, default=.999), p.add_argument('--clutter', type=float, default=1.)
    p.add_argument('--alike', type=float, default=1.), p.add_argument('--anchor', type=float, default=5.), p.add_argument('--hard', type=float, default=2.), p.add_argument('--distractors', type=int, default=3), p.add_argument('--teacher', default='slow'), p.add_argument('--frames', default='other'), p.add_argument('--zoom', type=int, default=0), p.add_argument('--nearest', type=int, default=0), p.add_argument('--tau', type=float, default=.1), p.add_argument('--masks'), p.add_argument('--tips', type=int, default=0), p.add_argument('--hand', type=float, default=0.)
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.device
    from yolo.data import DataManager
    rows = []
    for d in a.data:
        name, path, split, *tasks = d.split(':')
        rows += rows_of(DataManager(dict(data_path=path, dataset=name, split=split)), int(tasks[0]) if tasks else None)
    print(len(rows), 'boxes, no class read', flush=True)
    pretrain(a.init, rows, a.out, a.steps, batch=a.batch, workers=a.workers, rate=a.rate, momentum=a.momentum, clutter=a.clutter, alike=a.alike, anchor=a.anchor, hard=a.hard, distractors=a.distractors, teacher=a.teacher, frames=a.frames, zoom=a.zoom, nearest=a.nearest, tau=a.tau, masks=a.masks, tips=a.tips, hand=a.hand)
