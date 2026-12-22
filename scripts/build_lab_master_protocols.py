"""Writes the lab stream lab_inc7 and the four-dataset stream master_lab-core50-gc6d-instrument28.

    python scripts/build_lab_master_protocols.py ~/research/datasets/hand-camera-data

Needs core50_inc10, gc6d_inc10 and instrument28_inc7 (build_incremental_protocols.py, build_instrument_protocol.py): their images, boxes and test
sets are used as they are, so a dataset has the same test images alone and in the master stream.

Lab     Lab1-Clean, 14 objects, one per image. The published split draws single frames at random from one recording per object, so test frames
        lie between training frames; it is ignored. Recording = consecutive file numbers of one class. The last 30 % of every recording are
        test images, the 3 frames before them are dropped; a recording of fewer than 20 images is used for training only. Table and light are
        still those of training. 7 tasks of 2 classes in a random order; a class never returns.
Master  one task per dataset: run1 lab, run2 CORe50, run3 GraspClutter6D, run4 instruments. The 13 lab objects that GraspClutter6D has too are one
        class with them (see build_sequence_protocol.py). Files are named run<t>__color_<dataset>_<image>, test files run0__....
"""
import json
import os
import re
import sys
from collections import Counter
from itertools import groupby
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_incremental_protocols import write_meta
from build_sequence_protocol import HAND, OUT, hand_item, write

ORDER, TEST_SHARE, GAP, SEED = ['lab', 'core50', 'gc6d', 'instrument28'], .3, 3, 0


def lab_items(hand):
    """[(part, number, image, class, label line without class)]"""
    root = os.path.join(os.path.abspath(os.path.expanduser(hand)), 'Lab1-Clean')
    jobs = [(root, p, f[:-4]) for p in ('training', 'testing') for f in os.listdir(os.path.join(root, 'images', p))
            if os.path.exists(os.path.join(root, 'annotations', p, f[:-4] + '.png'))]
    with Pool(6) as pool:
        found = [x for x in pool.imap(hand_item, jobs, chunksize=16) if x]
    found = sorted((int(os.path.splitext(os.path.basename(x[1]))[0]), *x[1:]) for x in found)
    assert len({x[0] for x in found}) == len(found), 'file numbers are not unique'
    out = []
    for c, g in groupby(found, key=lambda x: x[2]):
        g = list(g)
        n = len(g) if len(g) < 20 else len(g) - round(TEST_SHARE * len(g))
        for i, (number, image, _, x1, y1, x2, y2) in enumerate(g):
            if i >= n or i < n - GAP or n == len(g):
                out.append(('test' if i >= n else 'train', number, image, c, f'{(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n'))
    return out


def new_root(name):
    root = os.path.join(OUT, name)
    for part in ('train', 'test'):
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(root, part, d))       # fails if the stream exists
    return root


def main(hand):
    lab, names = lab_items(hand), [n for n, _ in HAND.values()]
    tasks = [c.tolist() for c in np.array_split(np.random.default_rng(SEED).permutation(len(names)), 7)]
    task_of = {c: t for t, cs in enumerate(tasks, 1) for c in cs}
    root, master = new_root('lab_inc7'), new_root('master_' + '-'.join(ORDER))
    for part, number, image, c, box in lab:
        run = (task_of[c], 1) if part == 'train' else (0, 0)
        for r, t in zip((root, master), run):
            write(r, part, f'run{t}__color_lab_{number:04d}', image, [f'{c} {box}'])
    write_meta(root, names, dict(seed=SEED, unit='class', tasks=tasks, class_names=[[names[c] for c in t] for t in tasks], test='last 30 % of every recording'))
    for task, dataset in enumerate(ORDER[1:], 2):
        source_root = os.path.join(OUT, dataset + ('_inc7' if dataset == 'instrument28' else '_inc10'))
        with open(os.path.join(source_root, 'data.yaml')) as f:
            own = json.loads(f.readline()[len('names: '):])
        shared = {o - 1: i for i, (_, objects) in enumerate(HAND.values()) for o in objects} if dataset == 'gc6d' else {}
        remap = {}
        for c, n in enumerate(own):
            if c not in shared:
                names.append(n)
            remap[c] = shared.get(c, len(names) - 1)
        for part in ('train', 'test'):
            source = os.path.join(source_root, part)
            for f in sorted(os.listdir(os.path.join(source, 'images'))):
                stem = os.path.splitext(f)[0]
                with open(os.path.join(source, 'labels', stem + '.txt')) as h:
                    boxes = [line.split(' ', 1) for line in h]
                write(master, part, f"run{task if part == 'train' else 0}__color_{dataset}_{stem.split('__color_')[1]}", os.path.join(source, 'images', f),
                      [f'{remap[int(c)]} {rest}' for c, rest in boxes])
    assert len(set(names)) == len(names), [n for n, k in Counter(names).items() if k > 1]
    write_meta(master, names, dict(unit='dataset', tasks=ORDER))
    print(len(names), 'classes')


if __name__ == '__main__':
    main(sys.argv[1])
