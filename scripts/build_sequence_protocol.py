"""Writes the three-task stream hand-camera-data (Lab1-Clean) -> CORe50 -> GraspClutter6D, one task per dataset.

    python scripts/build_sequence_protocol.py ~/research/datasets/hand-camera-data

Needs core50_inc10 and gc6d_inc10 of build_incremental_protocols.py; their images, boxes and test sets are used as they are.
Out: data/yolo_protocols/seq_hand_core50_gc6d with names run<task>__color_<dataset>_<image> (test: run0__...), read by main_sequence.py.

Hand camera: the released training / testing split. One object per image, given as a mask; its box encloses the mask, without specks smaller
than 5 % of the largest part. The table (1) and unlabelled pixels (0) are no objects. Objects with fewer than 20 training images are left out
with their images. The dataset has no class names; HAND was read off the images.
Shared classes: 13 of the 14 hand-camera objects are YCB objects that are also in GraspClutter6D. They were matched by eye and are one class
here, so they return in task 3. The hand camera has one clamp label, so the two clamp sizes of GraspClutter6D (35, 36) are one class too.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage

OUT = 'data/yolo_protocols'
# mask value: (name, GraspClutter6D objects)
HAND = {2: ('adjustable_wrench', [32]), 6: ('sugar_box', [11]), 7: ('clamp', [35, 36]), 8: ('gelatin_box_strawberry', [16]), 9: ('hammer', [38]),
        10: ('knife', [21]), 11: ('coffee_can', [9]), 12: ('mustard_bottle', [12]), 13: ('phillips_screwdriver', [34]), 14: ('spam_can', [17]),
        15: ('pudding_box_chocolate', [15]), 16: ('bowl', [27]), 17: ('flat_screwdriver', [33]), 18: ('skillet', [])}


def hand_item(job):
    """(part, image path, class or None, relative x1, y1, x2, y2)"""
    root, part, stem = job
    mask = np.array(Image.open(os.path.join(root, 'annotations', part, stem + '.png')))
    values = [int(v) for v in np.unique(mask) if v > 1]
    assert mask.ndim == 2 and len(values) == 1, (stem, values)
    if values[0] not in HAND:
        return None
    parts, _ = ndimage.label(mask == values[0])
    size = np.bincount(parts.ravel())
    size[0] = 0
    y, x = np.where(np.isin(parts, np.where(size >= .05 * size.max())[0]))
    h, w = mask.shape
    return part, os.path.join(root, 'images', part, stem + '.jpg'), list(HAND).index(values[0]), x.min() / w, y.min() / h, (x.max() + 1) / w, (y.max() + 1) / h


def write(root, part, name, image, lines):
    link = os.path.join(root, part, 'images', name + os.path.splitext(image)[1])
    os.symlink(os.path.realpath(image), link)
    with open(os.path.join(root, part, 'labels', name + '.txt'), 'w') as f:
        f.writelines(lines)


def main(hand):
    hand, root = os.path.join(os.path.abspath(os.path.expanduser(hand)), 'Lab1-Clean'), os.path.join(OUT, 'seq_hand_core50_gc6d')
    for part in ('train', 'test'):
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(root, part, d))       # fails if the stream exists
    names, remap = [n for n, _ in HAND.values()], {}
    for dataset in ('core50', 'gc6d'):
        with open(os.path.join(OUT, f'{dataset}_inc10', 'data.yaml')) as f:
            own = json.loads(f.readline()[len('names: '):])
        shared = {o - 1: i for i, (_, objects) in enumerate(HAND.values()) for o in objects} if dataset == 'gc6d' else {}
        remap[dataset] = {}
        for c, n in enumerate(own):
            if c not in shared:
                names.append(n)
            remap[dataset][c] = shared.get(c, len(names) - 1)
    jobs = [(hand, p, f[:-4]) for p in ('training', 'testing') for f in sorted(os.listdir(os.path.join(hand, 'images', p)))
            if os.path.exists(os.path.join(hand, 'annotations', p, f[:-4] + '.png'))]
    with Pool(6) as pool:
        for item in pool.imap(hand_item, jobs, chunksize=16):
            if item:
                part, image, c, x1, y1, x2, y2 = item
                stem = os.path.splitext(os.path.basename(image))[0]
                write(root, *(('train', f'run1__color_hand_{stem}') if part == 'training' else ('test', f'run0__color_hand_{stem}')), image,
                      [f'{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n'])
    for task, dataset in enumerate(('core50', 'gc6d'), 2):
        for part in ('train', 'test'):
            source = os.path.join(OUT, f'{dataset}_inc10', part)
            for f in sorted(os.listdir(os.path.join(source, 'images'))):
                stem, run = os.path.splitext(f)[0], task if part == 'train' else 0
                with open(os.path.join(source, 'labels', stem + '.txt')) as h:
                    boxes = [line.split(' ', 1) for line in h]
                write(root, part, f"run{run}__color_{dataset}_{stem.split('__color_')[1]}", os.path.join(source, 'images', f),
                      [f'{remap[dataset][int(c)]} {rest}' for c, rest in boxes])
    with open(os.path.join(root, 'data.yaml'), 'w') as f:
        f.write(f'names: {json.dumps(names)}\n')
    print(len(names), 'classes')


if __name__ == '__main__':
    main(sys.argv[1])
