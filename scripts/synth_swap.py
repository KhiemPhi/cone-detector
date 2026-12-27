"""New held poses inside real frames: the instrument a hand holds is erased and another one of the same task, at a
new angle, is put in the same hand. Frame, arm, hand and light stay as filmed; there is one instrument per frame.

    python scripts/synth_swap.py <protocol dir> <instrument cut-outs> <hand cut-outs> <new protocol dir> [share] [seed]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_poses import clean, posed          # noqa: E402
from synth_grips import grip, lay             # noqa: E402

PAD = 6


def swapped(image, tool, hand, point, cut, gen, tries=12):
    """(new frame, box of the new instrument) or None. tool, hand: masks of the frame; point: where the hand holds."""
    height, width = image.shape[:2]
    wide = cv2.dilate(tool.astype(np.uint8), np.ones((13, 13), np.uint8))
    empty = cv2.inpaint(image, wide, 7, cv2.INPAINT_TELEA)                  # the frame without its instrument
    closed = cv2.morphologyEx(hand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)).astype(bool)
    fingers = hand | (closed & wide.astype(bool))                           # the hand, with the stripes the instrument hid
    ys, xs = np.where(tool)
    long_side = max(xs.max() - xs.min(), ys.max() - ys.min())
    for _ in range(tries):
        piece = posed(cut, gen, long_side / .85)
        if piece is None:
            continue
        h, w = piece.shape[:2]
        at = grip(piece[..., 3], gen)
        x, y = int(point[0] - at[0]), int(point[1] - at[1])
        if x < 4 or y < 4 or x + w > width - 4 or y + h > height - 4:
            continue
        mask = np.zeros((height, width), bool)
        mask[y:y + h, x:x + w] = piece[..., 3] > 127
        hidden = (mask & fingers).sum() / max(mask.sum(), 1)
        if not .04 < hidden < .4:
            continue
        out = empty.copy()
        lay(out, piece, x, y)
        over = cv2.GaussianBlur(fingers.astype(np.float32), (5, 5), 0)[..., None]
        out = (over * empty + (1 - over) * out).astype(np.uint8)            # the fingers close over it
        return out, (x, y, x + w, y + h)
    return None


def main(root, cuts, hands, out, share=.5, seed=0):
    gen = np.random.default_rng(seed)
    tools, held = {}, {}
    for file in os.listdir(cuts):
        if file.startswith('index_'):
            for line in open(os.path.join(cuts, file)):
                row = line.split()
                if .08 <= float(row[2]) <= .8:                               # whole instruments only
                    tools.setdefault(row[0].split('__')[0], []).append(row)
    for file in os.listdir(hands):
        if file.startswith('index_'):
            for line in open(os.path.join(hands, file)):
                row = line.split()
                held[row[0][:-4]] = row
    for part in ('images', 'labels'):
        os.makedirs(os.path.join(out, 'train', part), exist_ok=True)
    for name in ('test', 'data.yaml', 'schedule.json'):
        if not os.path.lexists(os.path.join(out, name)):
            os.symlink(os.path.abspath(os.path.join(root, name)), os.path.join(out, name))
    names = sorted(os.listdir(os.path.join(root, 'train', 'images')))
    place, made = {}, 0
    for count, name in enumerate(names):
        run = name.split('__')[0]
        k = place[run] = place.get(run, -1) + 1
        stem = os.path.splitext(name)[0]
        source = os.path.join(root, 'train', 'images', name)
        target = os.path.join(out, 'train', 'images', name)
        rows = [line.split()[:5] for line in open(os.path.join(root, 'train', 'labels', stem + '.txt')) if line.strip()]
        if os.path.lexists(target):
            os.remove(target)
        result = None
        own = os.path.join(cuts, f'{stem}_0.png')
        if k % 10 != 9 and gen.random() < share and stem in held and run in tools and len(rows) == 1 and os.path.exists(own):
            image = cv2.imread(source)
            height, width = image.shape[:2]
            x, y, w, h = (float(v) for v in rows[0][1:5])
            x1, y1 = max(int((x - w / 2) * width) - PAD, 0), max(int((y - h / 2) * height) - PAD, 0)
            alpha = cv2.imread(own, cv2.IMREAD_UNCHANGED)[..., 3] > 127
            tool = np.zeros((height, width), bool)
            tool[y1:y1 + alpha.shape[0], x1:x1 + alpha.shape[1]] = alpha
            _, gx, gy, _, hx, hy = held[stem]
            crop = cv2.imread(os.path.join(hands, stem + '.png'), cv2.IMREAD_UNCHANGED)[..., 3] > 127
            hand = np.zeros((height, width), bool)
            hand[int(hy):int(hy) + crop.shape[0], int(hx):int(hx) + crop.shape[1]] = crop
            cut_name, c = tools[run][gen.integers(len(tools[run]))][:2]
            cut = cv2.imread(os.path.join(cuts, cut_name), cv2.IMREAD_UNCHANGED)
            mask = clean(cut[..., 3])
            if mask is not None and tool.sum() > 500:
                cut[..., 3] = mask
                result = swapped(image, tool, hand, (float(gx) + int(hx), float(gy) + int(hy)), cut, gen)
        if result is None:
            os.symlink(os.path.realpath(source), target)
        else:
            new, (bx1, by1, bx2, by2) = result
            cv2.imwrite(target, new, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows = [[c, f'{(bx1 + bx2) / 2 / width:.6f}', f'{(by1 + by2) / 2 / height:.6f}', f'{(bx2 - bx1) / width:.6f}', f'{(by2 - by1) / height:.6f}']]
            made += 1
        with open(os.path.join(out, 'train', 'labels', stem + '.txt'), 'w') as f:
            for r in rows:
                f.write(' '.join(r) + '\n')
        if count % 500 == 0:
            print(count, 'of', len(names), flush=True)
    print('frames with a swapped instrument:', made, 'of', len(names))


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else .5, int(a[6]) if len(a) > 6 else 0)
