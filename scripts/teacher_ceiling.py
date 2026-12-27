"""How well can a frozen teacher name the boxes of the held-out streams? Encoders x ways of showing it the instrument.

    python scripts/teacher_ceiling.py <device> <timm model>[@size] [views, comma separated] [cut-outs dir]

Views of a labelled box:
    squash    the box with 10 % margin, resized to a square (what the experiments used so far)
    box       the same crop with its proportions kept, padded to a square
    masked    the instrument alone (its SAM 2 cut-out) on grey, proportions kept
    level     the cut-out turned so that its long axis lies flat, cropped tight; the feature is the mean over the two
              directions it can then point in (and their mirror images)
Features go to logs/teacher/ceiling/<model>_<view>.pt. Cones are written from the training streams; reported: share of the
boxes of the held-out streams that are named right, alone and with the belief of the stream (yolo/distill.py), by held-out video.
"""
import os
import re
import sys

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

sys.path.insert(0, '.')
from yolo import distill                    # noqa: E402
from yolo.crop_memory import CropMemory     # noqa: E402
from yolo.data import _folder               # noqa: E402

ROOT, GREY = 'data/yolo_protocols/instrument28_inc7_heldout', 124


def square(crop, size, fill=GREY):
    h, w = crop.shape[:2]
    s = size / max(h, w)
    crop = cv2.resize(crop, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((size, size, 3), fill, np.uint8)
    y, x = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return out


def on_grey(cut):
    a = cut[..., 3:].astype(np.float32) / 255
    return (a * cut[..., :3] + (1 - a) * GREY).astype(np.uint8)


def level(cut):
    """the cut-out with its long axis flat, cropped to the mask"""
    ys, xs = np.where(cut[..., 3] > 127)
    if len(ys) < 30:
        return cut
    p = np.stack([xs, ys], 1).astype(np.float32)
    _, _, v = np.linalg.svd(p - p.mean(0), full_matrices=False)
    angle = np.degrees(np.arctan2(v[0, 1], v[0, 0]))
    h, w = cut.shape[:2]
    side = int(np.hypot(h, w)) + 4
    canvas = np.zeros((side, side, 4), np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    canvas[y:y + h, x:x + w] = cut
    canvas = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.), (side, side), flags=cv2.INTER_LINEAR)
    ys, xs = np.where(canvas[..., 3] > 127)
    return canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else cut


def views(path, box, cut, size, wanted):
    """{view: [pictures (size, size, 3) BGR]}"""
    out = {}
    if 'squash' in wanted or 'box' in wanted:
        image = cv2.imread(path)
        H, W = image.shape[:2]
        x1, y1, x2, y2 = box
        dx, dy = .1 * (x2 - x1), .1 * (y2 - y1)
        left, top = int(max(0, x1 - dx) * W), int(max(0, y1 - dy) * H)
        crop = image[top:max(int(min(1, y2 + dy) * H), top + 2), left:max(int(min(1, x2 + dx) * W), left + 2)]
        out['squash'], out['box'] = [cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)], [square(crop, size)]
    if cut is not None:
        out['masked'] = [square(on_grey(cut), size)]
        if 'level' in wanted:
            flat = square(on_grey(level(cut)), size)
            out['level'] = [flat, flat[::-1, ::-1].copy(), flat[:, ::-1].copy(), flat[::-1].copy()]
        if 'ends' in wanted:                                     # the two ends of the levelled instrument, enlarged: where look-alikes differ
            tight = on_grey(level(cut))
            w = max(int(.4 * tight.shape[1]), 2)
            left, right = square(tight[:, :w], size), square(tight[:, -w:][:, ::-1], size)
            out['ends'] = [left, right, left[::-1].copy(), right[::-1].copy()]
    return {k: v for k, v in out.items() if k in wanted}


def report(name, parts, names):
    (x, y), (q, t) = parts['train'], parts['test']
    memory = CropMemory(x.shape[1], 8)
    memory.write(x, y)
    p = memory.probabilities(q, sorted(memory.means))['fused']
    right = np.array(sorted(memory.means))[p.argmax(1)] == t
    with_belief = distill.along_streams(names, [np.array([[0, 0, 0, 1, 1, 1.]])] * len(names), p, None)
    video = np.array([int(re.search(r'_(\d)_\d+\.jpg', n).group(1)) for n in names])
    print(f'{name:60s} {100 * right.mean():5.1f}   with belief {100 * (np.array(sorted(memory.means))[with_belief.argmax(1)] == t).mean():5.1f}   '
          + '  '.join(f'video {v}: {100 * right[video == v].mean():.1f}' for v in (1, 2, 3)), flush=True)
    return p


def main(device, name, wanted=('squash', 'box', 'masked', 'level'), cuts='data/cutouts/instrument28_timesplit'):
    device = f'cuda:{device}'
    model, _, size = name.partition('@')
    os.makedirs('logs/teacher/ceiling', exist_ok=True)
    files = {v: f'logs/teacher/ceiling/{name.replace("@", "_")}_{v}.pt' for v in wanted}
    todo = [v for v in wanted if not os.path.exists(files[v])]
    cut_of = {f.split('__', 1)[-1]: os.path.join(cuts, f) for f in os.listdir(cuts) if f.endswith('.png')}
    items = {part: [x for x in _folder(ROOT, part) if x[1]] for part in ('train', 'test')}
    if todo:
        net = timm.create_model(model, pretrained=True, num_classes=0, **(dict(img_size=int(size)) if size else {})).to(device).eval()
        cfg = net.pretrained_cfg
        size = int(size) if size else cfg['input_size'][-1]
        mean, std = (torch.tensor(cfg[k]).view(1, 3, 1, 1).to(device) for k in ('mean', 'std'))
        store = {v: {part: [] for part in items} for v in todo}

        @torch.no_grad()
        def flush(batch, part):
            for v in todo:
                pictures = [p for row in batch for p in row[v]]
                x = torch.from_numpy(np.stack(pictures)[..., ::-1].copy()).permute(0, 3, 1, 2).float().to(device) / 255
                with torch.autocast('cuda', dtype=torch.float16):
                    f = net((x - mean) / std).float()
                per = len(batch[0][v])
                store[v][part].append(F.normalize(F.normalize(f, dim=1).view(len(batch), per, -1).mean(1), dim=1).double().cpu())
            batch.clear()
        for part, rows in items.items():
            batch = []
            for path, boxes in rows:
                for i, b in enumerate(boxes):
                    key = os.path.splitext(os.path.basename(path))[0].split('__', 1)[-1] + f'_{i}.png'
                    cut = cv2.imread(cut_of[key], cv2.IMREAD_UNCHANGED) if key in cut_of else None
                    got = views(path, b[1:], cut, size, todo)
                    for v in todo:                                   # no cut-out: the plain box stands in
                        if v not in got:
                            fallback = views(path, b[1:], None, size, ['box'])['box']
                            got[v] = fallback * (4 if v in ('level', 'ends') else 1)
                    batch.append(got)
                    if len(batch) == 16:
                        flush(batch, part)
            if batch:
                flush(batch, part)
        for v in todo:
            torch.save({part: torch.cat(store[v][part]) for part in items}, files[v])
    labels = {part: np.array([int(b[0]) for _, boxes in rows for b in boxes]) for part, rows in items.items()}
    names = [os.path.basename(path) for path, boxes in items['test'] for _ in boxes]
    feats = {v: torch.load(files[v]) for v in wanted}
    for v in wanted:
        report(f'{name} {v}', {part: (feats[v][part], labels[part]) for part in items}, names)
    if len(wanted) > 1:
        both = {part: (F.normalize(torch.cat([feats[v][part] for v in wanted], 1), dim=1), labels[part]) for part in items}
        report(f'{name} {"+".join(wanted)}', both, names)


if __name__ == '__main__':
    a = sys.argv
    main(int(a[1]), a[2], *( [a[3].split(',')] if len(a) > 3 else [] ), *a[4:5])
