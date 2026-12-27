"""New held poses: a cut-out instrument at a new pose on a training frame, with a hand painted around it by an
inpainting diffusion model. The instrument's own pixels are kept outside a small grip zone.

    ~/venvs/diffusion/bin/python scripts/diffuse_hands.py <protocol dir> <cut-out dir> <new protocol dir> <device>
        [share] [part] [parts] [limit]

A `share` of the training frames (never the held-out ones) gets one such instrument of the same task with its label.
"""
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_poses import clean, overlap, posed   # noqa: E402

SIDE = 1024
WORK = 1024
THRESH = float(os.environ.get("THRESH", .35))
PROMPTS = ('a photo of a bare human hand holding a thin steel surgical instrument between the fingers, seen from above, sharp, realistic skin',
           'a photo of a hand in a blue nitrile glove holding a thin steel surgical instrument between the fingers, seen from above, sharp')
AVOID = 'deformed hand, extra fingers, blurry, cartoon, drawing, text, two hands, extra tools'


def grip(alpha, gen):
    """(the point where the hand holds, unit direction of the instrument, its length) from the mask"""
    ys, xs = np.where(alpha > 127)
    points = np.stack([xs, ys], 1).astype(np.float32)
    centre = points.mean(0)
    _, _, v = np.linalg.svd(points - centre, full_matrices=False)
    along = (points - centre) @ v[0]
    low, high = along.min(), along.max()
    bins = np.histogram(along, bins=24, range=(low, high))[0]
    inner = bins[3:-3]
    if inner.min() < .25 * np.median(bins):                 # the gap the first hand left
        at = low + (3 + int(inner.argmin()) + .5) / 24 * (high - low)
    else:
        at = low + gen.uniform(.3, .7) * (high - low)
    return centre + at * v[0], v[0], high - low


def hand_zone(shape, alpha, gen):
    """(the pixels the model paints, the pixels of the instrument it may paint over)"""
    point, along, length = grip(alpha, gen)
    across = np.array([-along[1], along[0]]) * (1 if gen.random() < .5 else -1)
    across = across + along * gen.uniform(-.5, .5)
    across /= np.linalg.norm(across)
    zone = np.zeros(shape, np.uint8)
    radius = int(length * gen.uniform(.22, .3))
    cv2.circle(zone, tuple(int(v) for v in point), radius, 255, -1)
    far = point + across * 2 * max(shape)                    # the arm leaves the picture
    cv2.line(zone, tuple(int(v) for v in point), tuple(int(v) for v in far), 255, int(radius * 1.5))
    over = np.zeros(shape, np.uint8)
    cv2.circle(over, tuple(int(v) for v in point), int(radius * .45), 255, -1)
    return zone, over


def main(root, cuts, out, device, share=.5, part=0, parts=1, limit=0, seed=0):
    from diffusers import AutoPipelineForInpainting
    gen = np.random.default_rng(seed + part)
    pipe = AutoPipelineForInpainting.from_pretrained('diffusers/stable-diffusion-xl-1.0-inpainting-0.1', torch_dtype=torch.float16, variant='fp16').to(f'cuda:{device}')
    pipe.set_progress_bar_config(disable=True)
    index = {}
    for file in os.listdir(cuts):
        if file.startswith('index_'):
            for line in open(os.path.join(cuts, file)):
                name, c, cover = line.split()
                if .03 <= float(cover) <= .8:
                    index.setdefault(name.split('__')[0], []).append((name, c))
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(out, 'train', d), exist_ok=True)
    for name in ('test', 'data.yaml', 'schedule.json'):
        if not os.path.lexists(os.path.join(out, name)):
            os.symlink(os.path.abspath(os.path.join(root, name)), os.path.join(out, name))
    names = sorted(os.listdir(os.path.join(root, 'train', 'images')))
    place, chosen = {}, []
    pick = np.random.default_rng(seed)
    for name in names:                                       # the same choice whatever the part
        run = name.split('__')[0]
        k = place[run] = place.get(run, -1) + 1
        chosen.append(k % 10 != 9 and pick.random() < share and run in index)
    made = 0
    for count, (name, use) in enumerate(zip(names, chosen)):
        if count % parts != part:
            continue
        run, stem = name.split('__')[0], os.path.splitext(name)[0]
        source = os.path.join(root, 'train', 'images', name)
        target = os.path.join(out, 'train', 'images', name)
        rows = [line.split()[:5] for line in open(os.path.join(root, 'train', 'labels', stem + '.txt')) if line.strip()]
        if os.path.lexists(target):
            os.remove(target)
        done = False
        if use and not (limit and made >= limit):
            image = cv2.imread(source)
            height, width = image.shape[:2]
            side = min(SIDE, height, width)
            boxes = [[(float(r[1]) - float(r[3]) / 2) * width, (float(r[2]) - float(r[4]) / 2) * height,
                      (float(r[1]) + float(r[3]) / 2) * width, (float(r[2]) + float(r[4]) / 2) * height] for r in rows]
            best = None
            for _ in range(30):                              # the square that hides least of the labelled instrument
                x, y = int(gen.integers(0, width - side + 1)), int(gen.integers(0, height - side + 1))
                o = overlap([x, y, x + side, y + side], boxes)
                if best is None or o < best[0]:
                    best = (o, x, y)
            _, x0, y0 = best
            cut_name, c = index[run][gen.integers(len(index[run]))]
            cut = cv2.imread(os.path.join(cuts, cut_name), cv2.IMREAD_UNCHANGED)
            alpha = clean(cut[..., 3])
            piece = None
            if alpha is not None:
                cut[..., 3] = alpha
                piece = posed(cut, gen, side * .9)
            if piece is not None and max(piece.shape[:2]) < side - 40:
                h, w = piece.shape[:2]
                px, py = int(gen.integers(20, side - w - 19)), int(gen.integers(20, side - h - 19))
                square = image[y0:y0 + side, x0:x0 + side].copy()
                a = np.zeros((side, side), np.float32)
                a[py:py + h, px:px + w] = cv2.GaussianBlur(piece[..., 3] / 255., (3, 3), 0)
                colour = np.zeros((side, side, 3), np.float32)
                colour[py:py + h, px:px + w] = piece[..., :3]
                start = (a[..., None] * colour + (1 - a[..., None]) * square).astype(np.uint8)
                zone, over = hand_zone((side, side), (a * 255).astype(np.uint8), gen)
                paint = zone.copy()
                paint[(a > .3) & (over == 0)] = 0            # the instrument stays, but for the grip
                paint = cv2.dilate(paint, np.ones((5, 5), np.uint8))
                paint[(a > .3) & (over == 0)] = 0
                first = Image.fromarray(cv2.cvtColor(start, cv2.COLOR_BGR2RGB)).resize((WORK, WORK))
                zone_image = Image.fromarray(paint).resize((WORK, WORK))
                for attempt in range(3):                     # the model sometimes paints table instead of a hand
                    result = pipe(prompt=PROMPTS[int(gen.integers(2))], negative_prompt=AVOID, image=first, mask_image=zone_image,
                                  height=WORK, width=WORK, num_inference_steps=20, guidance_scale=8., strength=1.,
                                  generator=torch.Generator(f'cuda:{device}').manual_seed(int(gen.integers(1 << 30)))).images[0]
                    change = np.abs(np.asarray(result, np.float32) - np.asarray(first, np.float32)).mean(2)[np.asarray(zone_image) > 127]
                    print("changed", round(float((change > 30).mean()), 3), flush=True)
                    if (change > 30).mean() > THRESH:
                        break
                else:
                    piece = None
            if piece is not None and max(piece.shape[:2]) < side - 40:
                result = cv2.resize(cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR), (side, side))
                soft = cv2.GaussianBlur(paint, (9, 9), 0)[..., None] / 255.
                image[y0:y0 + side, x0:x0 + side] = (soft * result + (1 - soft) * start).astype(np.uint8)
                bx, by = x0 + px, y0 + py
                keep = []                                    # labels the square covered are dropped with their pixels' meaning
                for r, b in zip(rows, boxes):
                    if overlap([x0, y0, x0 + side, y0 + side], [b]) < .5 or overlap([bx, by, bx + w, by + h], [b]) < .1:
                        keep.append(r)
                rows = keep + [[c, f'{(bx + w / 2) / width:.6f}', f'{(by + h / 2) / height:.6f}', f'{w / width:.6f}', f'{h / height:.6f}']]
                cv2.imwrite(target, image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                made, done = made + 1, True
                if made % 20 == 0:
                    print(made, 'made;', count, 'of', len(names), flush=True)
        if not done:
            os.symlink(os.path.realpath(source), target)
        with open(os.path.join(out, 'train', 'labels', stem + '.txt'), 'w') as f:
            for r in rows:
                f.write(' '.join(r) + '\n')
    print('done:', made, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), float(a[5]) if len(a) > 5 else .5, int(a[6]) if len(a) > 6 else 0,
         int(a[7]) if len(a) > 7 else 1, int(a[8]) if len(a) > 8 else 0)
