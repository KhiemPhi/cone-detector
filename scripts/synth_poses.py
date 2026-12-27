"""New poses of the instruments from their cut-outs (scripts/sam_cutouts.py), pasted on training frames of the same task.

    python scripts/synth_poses.py <protocol dir> <cut-out dir> <new protocol dir> [share] [pastes] [seed]

The new protocol has the same test part. A `share` of the training frames (never the held-out ones: every tenth of a
task) gets `pastes` cut-outs of instruments of the same task, each turned by any angle, tilted (perspective), resized
and flipped, away from the boxes already there, with its own label. Other frames are linked unchanged.
"""
import os
import sys

import cv2
import numpy as np


def clean(alpha, least=.1):
    """the mask without its specks: parts under `least` of its area are dropped"""
    count, parts, stats, _ = cv2.connectedComponentsWithStats((alpha > 127).astype(np.uint8))
    area = stats[1:, cv2.CC_STAT_AREA]
    if not len(area):
        return None
    keep = [i + 1 for i, a in enumerate(area) if a >= least * area.sum()]
    return np.isin(parts, keep).astype(np.uint8) * 255


def posed(cut, gen, long_side):
    """the cut-out (BGRA) turned, tilted and resized, cropped to its mask"""
    h, w = cut.shape[:2]
    side = int(np.hypot(h, w)) + 8
    canvas = np.zeros((side, side, 4), np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    canvas[y:y + h, x:x + w] = cut
    if gen.random() < .5:
        canvas = canvas[:, ::-1].copy()
    scale = long_side * gen.uniform(.55, 1.1) / max(h, w)
    turn = cv2.getRotationMatrix2D((side / 2, side / 2), gen.uniform(0, 360), 1.)
    canvas = cv2.warpAffine(canvas, turn, (side, side), flags=cv2.INTER_LINEAR)
    # tilt: the plane of the instrument leans away from the camera about a random axis
    lean, axis = gen.uniform(0, .45), gen.integers(4)
    corners = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    moved = corners.copy()
    a, b = [(0, 1), (1, 2), (2, 3), (3, 0)][axis]          # the edge that moves away
    centre = corners.mean(0)
    for k in (a, b):
        moved[k] = centre + (corners[k] - centre) * (1 - lean)
    along = (corners[a] + corners[b]) / 2 - centre           # and comes closer to the middle (foreshortening)
    for k in (a, b):
        moved[k] -= along * lean * .6
    canvas = cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(corners, moved), (side, side), flags=cv2.INTER_LINEAR)
    size = max(int(side * scale), 8)
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ys, xs = np.where(canvas[..., 3] > 127)
    if len(ys) < 50:
        return None
    canvas = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    canvas[..., :3] = np.clip(canvas[..., :3] * gen.uniform(.8, 1.2) + gen.uniform(-12, 12), 0, 255)
    return canvas


def overlap(box, others):
    worst = 0.
    for o in others:
        w = min(box[2], o[2]) - max(box[0], o[0])
        h = min(box[3], o[3]) - max(box[1], o[1])
        if w > 0 and h > 0:
            worst = max(worst, w * h / min((box[2] - box[0]) * (box[3] - box[1]), (o[2] - o[0]) * (o[3] - o[1])))
    return worst


def main(root, cuts, out, share=.5, pastes=2, seed=0):
    gen = np.random.default_rng(seed)
    index = {}
    for file in os.listdir(cuts):
        if file.startswith('index_'):
            for line in open(os.path.join(cuts, file)):
                name, c, part = line.split()
                if .03 <= float(part) <= .8:
                    index.setdefault(name.split('__')[0], []).append((name, c))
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
        rows = [line.split() for line in open(os.path.join(root, 'train', 'labels', stem + '.txt')) if line.strip()]
        if os.path.lexists(target):
            os.remove(target)
        if k % 10 == 9 or gen.random() >= share or run not in index:
            os.symlink(os.path.realpath(source), target)
        else:
            image = cv2.imread(source)
            height, width = image.shape[:2]
            boxes = [[(float(r[1]) - float(r[3]) / 2) * width, (float(r[2]) - float(r[4]) / 2) * height,
                      (float(r[1]) + float(r[3]) / 2) * width, (float(r[2]) + float(r[4]) / 2) * height] for r in rows]
            long_side = max([max(b[2] - b[0], b[3] - b[1]) for b in boxes] + [.25 * max(height, width)])
            for _ in range(pastes):
                cut_name, c = index[run][gen.integers(len(index[run]))]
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
                a = cv2.GaussianBlur(piece[..., 3] / 255., (3, 3), 0)[..., None]
                image[y:y + h, x:x + w] = (a * piece[..., :3] + (1 - a) * image[y:y + h, x:x + w]).astype(np.uint8)
                boxes.append([x, y, x + w, y + h])
                rows.append([c, f'{(x + w / 2) / width:.6f}', f'{(y + h / 2) / height:.6f}', f'{w / width:.6f}', f'{h / height:.6f}'])
            cv2.imwrite(target, image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            made += 1
        with open(os.path.join(out, 'train', 'labels', stem + '.txt'), 'w') as f:
            for r in rows:
                f.write(' '.join(r[:5]) + '\n')
        if count % 500 == 0:
            print(count, 'of', len(names), flush=True)
    print('frames with pasted instruments:', made, 'of', len(names))


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], float(a[4]) if len(a) > 4 else .5, int(a[5]) if len(a) > 5 else 2, int(a[6]) if len(a) > 6 else 0)
