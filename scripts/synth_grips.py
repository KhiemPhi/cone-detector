"""New held poses from real pixels only: a cut-out instrument at a new pose, with a real hand cut from another frame
of the same task laid over its grip point, pasted on training frames of that task.

    python scripts/synth_grips.py <protocol dir> <instrument cut-outs> <hand cut-outs> <new protocol dir> [share] [pastes] [seed]
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_poses import clean, overlap, posed   # noqa: E402


def grip(alpha, gen):
    """where a hand would hold: the gap the first hand left in the mask, or a point 30-70 % along the instrument"""
    ys, xs = np.where(alpha > 127)
    points = np.stack([xs, ys], 1).astype(np.float32)
    centre = points.mean(0)
    _, _, v = np.linalg.svd(points - centre, full_matrices=False)
    along = (points - centre) @ v[0]
    low, high = along.min(), along.max()
    bins = np.histogram(along, bins=24, range=(low, high))[0]
    inner = bins[3:-3]
    if inner.min() < .25 * np.median(bins):
        at = low + (3 + int(inner.argmin()) + .5) / 24 * (high - low)
    else:
        at = low + gen.uniform(.3, .7) * (high - low)
    return centre + at * v[0]


def whole(hand, least=.85):
    """the hand if it is one piece (holes closed), else None"""
    alpha = cv2.morphologyEx((hand[..., 3] > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, parts, stats, _ = cv2.connectedComponentsWithStats(alpha)
    if count < 2:
        return None
    area = stats[1:, cv2.CC_STAT_AREA]
    if area.max() < least * area.sum():
        return None
    hand = hand.copy()
    hand[..., 3] = (parts == 1 + int(area.argmax())) * 255
    return hand


def turned(hand, point, gen, scale):
    """the hand (BGRA) resized and turned by any angle; its grip point in the new picture"""
    h, w = hand.shape[:2]
    side = int(np.hypot(h, w) * scale) + 8
    m = cv2.getRotationMatrix2D((w / 2, h / 2), gen.uniform(0, 360), scale)
    m[:, 2] += side / 2 - np.array([w / 2, h / 2])
    if gen.random() < .5:
        hand, point = hand[:, ::-1].copy(), (w - 1 - point[0], point[1])
    out = cv2.warpAffine(hand, m, (side, side), flags=cv2.INTER_LINEAR)
    return out, m @ np.array([point[0], point[1], 1.])


def lay(image, piece, x, y):
    """alpha-blend the BGRA piece on the image with its corner at (x, y); parts outside are cut"""
    h, w = piece.shape[:2]
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, image.shape[1]), min(y + h, image.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    part = piece[y1 - y:y2 - y, x1 - x:x2 - x].astype(np.float32)
    a = cv2.GaussianBlur(part[..., 3] / 255., (3, 3), 0)[..., None]
    image[y1:y2, x1:x2] = (a * part[..., :3] + (1 - a) * image[y1:y2, x1:x2]).astype(np.uint8)


def main(root, cuts, hands, out, share=.5, pastes=2, seed=0):
    gen = np.random.default_rng(seed)
    tools, held = {}, {}
    for folder, table in ((cuts, tools), (hands, held)):
        for file in os.listdir(folder):
            if file.startswith('index_'):
                for line in open(os.path.join(folder, file)):
                    row = line.split()
                    if folder == cuts and not .06 <= float(row[2]) <= .8:
                        continue
                    table.setdefault(row[0].split('__')[0], []).append(row)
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
        if k % 10 == 9 or gen.random() >= share or run not in tools or run not in held:
            os.symlink(os.path.realpath(source), target)
        else:
            image = cv2.imread(source)
            height, width = image.shape[:2]
            boxes = [[(float(r[1]) - float(r[3]) / 2) * width, (float(r[2]) - float(r[4]) / 2) * height,
                      (float(r[1]) + float(r[3]) / 2) * width, (float(r[2]) + float(r[4]) / 2) * height] for r in rows]
            long_side = max([max(b[2] - b[0], b[3] - b[1]) for b in boxes] + [.25 * max(height, width)])
            for _ in range(pastes):
                cut_name, c = tools[run][gen.integers(len(tools[run]))][:2]
                cut = cv2.imread(os.path.join(cuts, cut_name), cv2.IMREAD_UNCHANGED)
                alpha = clean(cut[..., 3])
                if alpha is None:
                    continue
                cut[..., 3] = alpha
                piece = posed(cut, gen, long_side)
                if piece is None or piece.shape[0] >= height or piece.shape[1] >= width:
                    continue
                h, w = piece.shape[:2]
                for _ in range(30):
                    x, y = int(gen.integers(0, width - w)), int(gen.integers(0, height - h))
                    if overlap([x, y, x + w, y + h], boxes) < .1:
                        break
                else:
                    continue
                tool = np.zeros((height, width), np.uint8)
                tool[y:y + h, x:x + w] = (piece[..., 3] > 127)
                scale = np.hypot(h, w) / np.hypot(*cut.shape[:2])
                point = grip(piece[..., 3], gen)
                for _ in range(4):                           # a hand that leaves most of the instrument in view
                    hand_name, gx, gy, _ = held[run][gen.integers(len(held[run]))]
                    hand = whole(cv2.imread(os.path.join(hands, hand_name), cv2.IMREAD_UNCHANGED))
                    if hand is None:
                        continue
                    hand, at = turned(hand, (float(gx), float(gy)), gen, scale * gen.uniform(.85, 1.15))
                    hx, hy = int(x + point[0] - at[0]), int(y + point[1] - at[1])
                    cover = np.zeros((height, width, 3), np.uint8)
                    lay(cover, np.dstack([hand[..., 3]] * 4), hx, hy)
                    hidden = (tool & (cover[..., 0] > 127)).sum() / max(tool.sum(), 1)
                    if .03 < hidden < .45:
                        break
                else:
                    continue
                lay(image, piece, x, y)
                lay(image, hand, hx, hy)
                boxes.append([x, y, x + w, y + h])
                rows.append([c, f'{(x + w / 2) / width:.6f}', f'{(y + h / 2) / height:.6f}', f'{w / width:.6f}', f'{h / height:.6f}'])
            cv2.imwrite(target, image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            made += 1
        with open(os.path.join(out, 'train', 'labels', stem + '.txt'), 'w') as f:
            for r in rows:
                f.write(' '.join(r) + '\n')
        if count % 500 == 0:
            print(count, 'of', len(names), flush=True)
    print('frames with re-gripped instruments:', made, 'of', len(names))


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else .5, int(a[6]) if len(a) > 6 else 2, int(a[7]) if len(a) > 7 else 0)
