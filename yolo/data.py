"""Continual detection data for YOLO26: recorded robot runs, or a protocol directory made by scripts/build_yolo_protocols.py.

Both are read from a YOLO dataset directory ({train,val,test}/{images,labels}, data.yaml) with files named run<r>__color_<frame>.
An item is (image path, [(class, x1, y1, x2, y2)]), boxes relative to the image size.
"""
import json
import os
import re

import numpy as np

MIN_BOXES = 20   # classes with fewer training boxes are dropped


def read_labels(path):
    """box labels or polygon labels (the enclosing box is used)"""
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                v = line.split()
                if len(v) == 5:
                    cx, cy, w, h = map(float, v[1:])
                    out.append((int(v[0]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
                elif len(v) > 5:
                    xy = np.array(v[1:], float).reshape(-1, 2)
                    out.append((int(v[0]), *xy.min(0).tolist(), *xy.max(0).tolist()))
    return out


def read_names(root):
    """class names of data.yaml, written as a list in one line or as 'index: name' lines"""
    names = {}
    with open(os.path.join(root, 'data.yaml')) as f:
        for line in f:
            if line.startswith('names: ['):
                return dict(enumerate(json.loads(line[len('names: '):])))
            m = re.match(r'\s+(\d+): (.+)', line)
            if m:
                names[int(m.group(1))] = m.group(2).strip()
    return names


def run_and_frame(path):
    run, frame = re.match(r'run(\d+)__color_(.+)', os.path.splitext(os.path.basename(path))[0]).groups()
    return int(run), int(frame) if frame.isdigit() else frame


def _folder(root, part):
    d = os.path.join(root, part)
    return [(os.path.join(d, 'images', n), read_labels(os.path.join(d, 'labels', os.path.splitext(n)[0] + '.txt')))
            for n in sorted(os.listdir(os.path.join(d, 'images')))]


def _by_run(items):
    out = {}
    for x in items:
        out.setdefault(run_and_frame(x[0])[0], []).append(x)
    return out


def robot_runs(root, split):
    """Time split of every run: first 70 % of its frames for training, next 10 % held out, last 20 % for testing.
    Tasks follow the collection order. A task has all labels of its runs, so objects of earlier tasks recur with labels."""
    parts = dict(train=[], val=[], test=[])
    runs = _by_run(_folder(root, 'train') + _folder(root, 'val') + _folder(root, 'test'))
    for items in runs.values():
        items.sort(key=lambda x: run_and_frame(x[0])[1])
        a, b = int(.7 * len(items)), int(.8 * len(items))
        parts['train'] += items[:a]
        parts['val'] += items[a:b]
        parts['test'] += items[b:]
    order = sorted(runs)
    size = {'runs': 1, 'blocks': 8, 'joint': len(order)}[split]
    return parts, [order[k:k + size] for k in range(0, len(order), size)]


def protocol(root, split):
    """prebuilt tasks; every tenth training image of a task is held out"""
    parts = dict(train=[], val=[], test=_folder(root, 'test'))
    runs = _by_run(_folder(root, 'train'))
    for r in sorted(runs):
        parts['train'] += [x for k, x in enumerate(runs[r]) if k % 10 != 9]
        parts['val'] += runs[r][9::10]
    if split == 'joint':   # an image of several tasks is listed once per task with that task's labels only: merge them
        merged = {}
        for path, boxes in parts['train']:
            merged.setdefault(run_and_frame(path)[1], (path, []))[1].extend(boxes)
        parts['train'] = list(merged.values())
        parts['val'] = [x for x in parts['val'] if run_and_frame(x[0])[1] not in merged]
        return parts, [sorted(runs)]
    return parts, [[r] for r in sorted(runs)]


class DataManager:
    def __init__(self, args):
        root = os.path.abspath(args['data_path'])
        parts, groups = (robot_runs if args['dataset'] == 'lab1-robot' else protocol)(root, args['split'])
        count = np.bincount([b[0] for _, boxes in parts['train'] for b in boxes])
        kept = [c for c in range(len(count)) if count[c] >= MIN_BOXES]
        names, column = read_names(root), {c: i for i, c in enumerate(kept)}
        self.classes = [names[c] for c in kept]
        parts = {s: [(p, [(column[b[0]], *b[1:]) for b in boxes if b[0] in column]) for p, boxes in items] for s, items in parts.items()}
        self.n_images = {s: len(v) for s, v in parts.items()}
        self.groups, self.nb_tasks = groups, len(groups)
        self._train, self._val = ([[x for x in parts[s] if run_and_frame(x[0])[0] in g] for g in groups] for s in ('train', 'val'))
        first = {}
        for t, items in enumerate(self._train):
            for _, boxes in items:
                for b in boxes:
                    first.setdefault(b[0], t)
        self.tasks = [sorted(c for c in first if first[c] == t) for t in range(self.nb_tasks)]   # classes first seen in task t
        self.max_train = args.get('max_train')
        self.test = parts['test'][:args.get('max_test')]
        self.ground_truth = [np.array(boxes, float).reshape(-1, 5) for _, boxes in self.test]

    def seen(self, t):
        return sorted(sum(self.tasks[:t + 1], []))

    def task_images(self, t):
        """(training images, held-out images) of task t"""
        return self._train[t][:self.max_train], self._val[t]


def write_dataset(root, train, held_out, names, extra=None, single_class=False):
    """YOLO dataset of one task: linked images, label files with the given boxes and the `extra` pseudo-labels {path: boxes}"""
    for part, items in (('train', train), ('val', held_out)):
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(root, part, d), exist_ok=True)
        for path, boxes in items:
            boxes = boxes + ((extra or {}).get(path, []) if part == 'train' else [])
            if part == 'train' and not boxes:
                continue
            name = os.path.basename(path)
            link = os.path.join(root, part, 'images', name)
            if not os.path.lexists(link):
                os.symlink(os.path.realpath(path), link)
            with open(os.path.join(root, part, 'labels', os.path.splitext(name)[0] + '.txt'), 'w') as f:
                for c, x1, y1, x2, y2 in boxes:
                    f.write(f'{0 if single_class else int(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n')
    file = os.path.join(root, 'data.yaml')
    with open(file, 'w') as f:
        f.write(f'path: {os.path.abspath(root)}\ntrain: train/images\nval: val/images\nnames:\n')
        f.writelines(f'  {i}: {n}\n' for i, n in enumerate(['object'] if single_class else names))
    return file
