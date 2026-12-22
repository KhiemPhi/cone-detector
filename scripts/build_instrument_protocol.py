"""Writes class-incremental task streams of the 28-instrument surgical dataset as YOLO protocol directories.

    python scripts/build_instrument_protocol.py ~/research/datasets/instrument28/raw/yolo_dataset_28_instrument [--tasks 7 14 28]

Out: data/yolo_protocols/instrument28_inc<N>/ with {train,test}/{images,labels}, data.yaml and schedule.json, as read by yolo/data.py.
Files are named run<task>__color_<class>_<video>_<frame> (test: run0__color_...). Images are linked, not copied.

Classes  the 28 instruments, in a random order (--seed), are cut into N tasks; a task holds all training videos of its classes and no
         others, so a class never returns (unlike CORe50 and GC6D here). 28 tasks: one class per task.
Test     one whole video per instrument. The published train/val split is random by frame, so neighbouring frames of one video are on
         both sides; it is ignored. Every instrument has 3 videos (two have 4): bare hand on a table, bare hand on a cloth, and last a
         gloved hand on a cloth. --test-video last (default) tests on the gloved hand, which is then never seen in training;
         --test-video second-last tests on the bare hand on the cloth.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_incremental_protocols import write_label, write_meta


def read(source):
    """class names, {(class index, video): [(stem, image, boxes)]} in frame order"""
    with open(os.path.join(source, 'dataset.yaml')) as f:
        names = [line[2:].strip() for line in f if line.startswith('- ')]
    videos = {}
    for part in ('train', 'val'):
        for file in os.listdir(os.path.join(source, 'images', part)):
            stem = os.path.splitext(file)[0]
            name, video, _ = re.fullmatch(r'(.+)_(\d+)_(\d+)', stem).groups()
            boxes = []
            with open(os.path.join(source, 'labels', part, stem + '.txt')) as f:
                for line in f:
                    if line.strip():
                        c, x, y, w, h = line.split()
                        x, y, w, h = map(float, (x, y, w, h))
                        assert names[int(c)] == name, f'{stem}: label {names[int(c)]}'
                        boxes.append((int(c), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            videos.setdefault((names.index(name), int(video)), []).append((stem, os.path.join(source, 'images', part, file), boxes))
    return names, {k: sorted(v) for k, v in sorted(videos.items())}


def main(a):
    names, videos = read(os.path.expanduser(a.source))
    of = {c: [v for k, v in videos if k == c] for c in range(len(names))}
    test = {c: v[-1] if a.test_video == 'last' else v[-2] for c, v in of.items()}
    order = np.random.default_rng(a.seed).permutation(len(names)).tolist()
    for n in a.tasks:
        root = os.path.join(a.out, f'instrument28_inc{n}' + ('' if a.test_video == 'last' else '_clothtest'))
        assert not os.path.exists(root), f'{root} exists: remove it first, so that no file of another split stays behind'
        tasks = [c.tolist() for c in np.array_split(order, n)]
        for t, classes in enumerate(tasks, 1):
            for c in classes:
                for v in of[c]:
                    for stem, image, boxes in videos[c, v]:
                        write_label(root, *(('test', f'run0__color_{stem}') if v == test[c] else ('train', f'run{t}__color_{stem}')), image, boxes)
        write_meta(root, names, dict(seed=a.seed, unit='class', tasks=tasks, class_names=[[names[c] for c in t] for t in tasks],
                                     test_video={names[c]: v for c, v in test.items()}))
        print(f'{root}: {n} tasks of {len(tasks[0])} classes')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('--out', default='data/yolo_protocols')
    p.add_argument('--tasks', nargs='+', type=int, default=[7, 14, 28])
    p.add_argument('--test-video', choices=['last', 'second-last'], default='last')
    p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())
