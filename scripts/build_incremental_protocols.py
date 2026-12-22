"""Writes class-incremental task streams of CORe50 and GraspClutter6D as YOLO protocol directories, for 10, 20, 50 and 100 tasks.

    python scripts/build_incremental_protocols.py core50 ~/research/datasets/core50 [--tasks 10 20 50 100]
    python scripts/build_incremental_protocols.py gc6d ~/research/datasets/graspclutter6d [--tasks 10 20 50 100]

Out: data/yolo_protocols/<dataset>_inc<N>/ with {train,test}/{images,labels}, data.yaml and schedule.json (what each task holds).
Training files are named run<task>__color_<image>, test files run0__color_<image>, as read by yolo/data.py `protocol`.
In both datasets new classes keep arriving over the first 80 % of the tasks; the last 20 % only revisit known classes.

CORe50 (50 objects, one per image). A clip is one object in one of the 8 training sessions (1, 2, 4, 5, 6, 8, 9, 11): 400 clips.
        Objects, in a random order, are introduced evenly over the first 80 % of the tasks (at most 50 tasks); each task holds
        400/N clips: the first clip of its new objects, filled up with further sessions of objects already seen, the object
        with the most clips left per remaining task first. Every 10th frame of a training clip and every 20th frame of the
        test sessions 3, 7 and 10 is used. Images are linked, not copied.
GC6D    (200 objects, cluttered; every object in an image is labelled). Every 5th scene (id % 5 == 4) is a test scene, the other
        800 are put in one order in which the number of classes seen grows evenly over the first 80 % of the order, and cut into N
        equal tasks; so the 20-task stream refines the 10-task stream, and so on. A scene's ~10 objects tend to arrive together,
        so with many tasks the new classes come in bursts. All images of a training scene are used; of a test scene 13 of its 52
        (one camera per viewpoint, the cameras taking turns). Images are stored once as JPEG, longer side 1024 px. Boxes are the
        visible boxes of objects at least 10 % visible.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image

INTRO = .8           # fraction of the tasks that introduce classes


def write_label(root, part, name, image, boxes):
    """boxes: [(class, x1, y1, x2, y2)] relative; image: file that the image entry links to"""
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(root, part, d), exist_ok=True)
    link = os.path.join(root, part, 'images', name + os.path.splitext(image)[1])
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(image), link)
    with open(os.path.join(root, part, 'labels', name + '.txt'), 'w') as f:
        for c, x1, y1, x2, y2 in boxes:
            f.write(f'{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n')


def write_meta(root, names, schedule):
    with open(os.path.join(root, 'data.yaml'), 'w') as f:
        f.write(f'names: {json.dumps(names)}\n')
    with open(os.path.join(root, 'schedule.json'), 'w') as f:
        json.dump(schedule, f)


# ---------------------------------------------------------------- CORe50

CORE50_TRAIN, CORE50_TEST = [1, 2, 4, 5, 6, 8, 9, 11], [3, 7, 10]


def core50_schedule(n_tasks, seed):
    """[[(object, session)] per task]: objects 0..49 introduced evenly over the first INTRO of the tasks, tasks of equal size"""
    rng = np.random.default_rng(seed)
    order, size = rng.permutation(50).tolist(), 400 // n_tasks
    intro_tasks = min(50, max(1, round(INTRO * n_tasks)))
    intro = {c: r * intro_tasks // 50 for r, c in enumerate(order)}
    pending = {c: [int(s) for s in rng.permutation(CORE50_TRAIN)] for c in order}
    tasks = []
    for t in range(n_tasks):
        task = [(c, pending[c].pop(0)) for c in order if intro[c] == t]
        while len(task) < size:
            active = [c for c in order if intro[c] <= t and pending[c]]
            c = max(active, key=lambda c: (len(pending[c]) / (n_tasks - max(t, intro[c])), -intro[c]))
            task.append((c, pending[c].pop(0)))
        tasks.append(task)
    assert not any(pending.values()), 'clips left over'
    return tasks


def core50(source, out, task_counts, seed):
    with open(os.path.join(source, 'core50_class_names.txt')) as f:
        names = [n.strip() for n in f.read().replace(',', ' ').split()]
    assert len(names) == 50, names
    frames = {}   # (object, session) -> [(stem, box)]; test frames under session in CORE50_TEST
    for part, step in (('train', 10), ('test', 20)):
        with open(os.path.join(source, f'core50_{part}.csv')) as f:
            for r in csv.DictReader(f):
                stem = os.path.splitext(r['Filename'])[0]
                _, session, obj, frame = stem.split('_')
                if int(frame) % step:
                    continue
                w, h = float(r['width']), float(r['height'])
                box = (int(r['class']) - 1, float(r['xmin']) / w, float(r['ymin']) / h, float(r['xmax']) / w, float(r['ymax']) / h)
                frames.setdefault((int(obj) - 1, int(session)), []).append((stem, box))

    def image(stem):
        _, session, obj, _ = stem.split('_')
        return os.path.join(source, 'core50_350x350', f's{int(session)}', f'o{int(obj)}', stem + '.png')
    for n in task_counts:
        root = os.path.join(out, f'core50_inc{n}')
        schedule = core50_schedule(n, seed)
        for t, task in enumerate(schedule, 1):
            for clip in task:
                for stem, box in frames[clip]:
                    write_label(root, 'train', f'run{t}__color_{stem}', image(stem), [box])
        for (obj, session), items in frames.items():
            if session in CORE50_TEST:
                for stem, box in items:
                    write_label(root, 'test', f'run0__color_{stem}', image(stem), [box])
        write_meta(root, names, dict(seed=seed, unit='[object, session]', tasks=[[list(c) for c in task] for task in schedule]))
        print(f'core50_inc{n}: {n} tasks of {len(schedule[0])} clips')


# ---------------------------------------------------------------- GraspClutter6D

GC6D_SIDE, MIN_VISIBLE = 1024, .1


def gc6d_order(objects, scenes, seed):
    """order of the training scenes: while fewer classes are seen than the even schedule asks for, take the scene with the most
    scenes it completes (all objects then seen) per new class; otherwise a scene without new classes"""
    rng = np.random.default_rng(seed)
    pool, order, seen = set(scenes), [], set()
    n_classes = len(set().union(*(objects[s] for s in scenes)))
    for i in range(len(scenes)):
        target = min(n_classes, n_classes * (i + 1) / (INTRO * len(scenes)))
        candidates = sorted(pool)
        rng.shuffle(candidates)
        free = [s for s in candidates if objects[s] <= seen]
        if len(seen) >= target and free:
            best = free[0]
        else:
            done = sum(objects[p] <= seen for p in pool)

            def gain(s):
                after = seen | objects[s]
                return ((sum(objects[p] <= after for p in pool) - done) / max(1, len(objects[s] - seen))
                        - .05 * abs(len(after) - target))
            best = max(candidates, key=gain)
        order.append(best)
        pool.remove(best)
        seen |= objects[best]
    return order


def gc6d_image(source, cache, scene, image_id):
    """JPEG copy, longer side GC6D_SIDE; returns (path, width, height) of the original"""
    path = os.path.join(cache, f'{scene:06d}_{image_id:06d}.jpg')
    size_file = path + '.size'
    if not os.path.exists(size_file):
        with Image.open(os.path.join(source, 'scenes', f'{scene:06d}', 'rgb', f'{image_id:06d}.png')) as im:
            im = im.convert('RGB')
            w, h = im.size
            r = GC6D_SIDE / max(w, h)
            if r < 1:
                im = im.resize((round(w * r), round(h * r)), Image.BILINEAR)
            im.save(path, quality=92)
        with open(size_file, 'w') as f:
            f.write(f'{w} {h}')
    with open(size_file) as f:
        w, h = map(int, f.read().split())
    return path, w, h


def gc6d_boxes(source, scene):
    """{image id: [(class, x1, y1, x2, y2) relative]} given the original size"""
    d = os.path.join(source, 'scenes', f'{scene:06d}')
    with open(os.path.join(d, 'scene_gt.json')) as f:
        gt = json.load(f)
    with open(os.path.join(d, 'scene_gt_info.json')) as f:
        info = json.load(f)
    out = {}
    for k in info:
        out[int(k)] = [(o['obj_id'] - 1, *i['bbox_visib']) for o, i in zip(gt[k], info[k])
                       if i['visib_fract'] >= MIN_VISIBLE and i['bbox_visib'][2] > 1 and i['bbox_visib'][3] > 1]
    return out


def gc6d(source, out, task_counts, seed):
    from concurrent.futures import ThreadPoolExecutor
    with open(os.path.join(source, 'split_info', 'obj_ids_per_scene.json')) as f:
        objects = {int(k): set(v) for k, v in json.load(f).items()}
    scenes = sorted(objects)
    test = [s for s in scenes if s % 5 == 4]
    train = [s for s in scenes if s % 5 != 4]
    order_file = os.path.join(out, f'gc6d_scene_order_seed{seed}.json')
    if os.path.exists(order_file):
        with open(order_file) as f:
            order = json.load(f)
    else:
        order = gc6d_order(objects, train, seed)
        os.makedirs(out, exist_ok=True)
        with open(order_file, 'w') as f:
            json.dump(order, f)
    cache = os.path.join(out, '_gc6d_images')
    os.makedirs(cache, exist_ok=True)

    def scene_items(scene, is_test):
        """[(image path, relative boxes)] of one scene"""
        boxes, items = gc6d_boxes(source, scene), []
        for k in sorted(boxes):
            view, camera = divmod(k - 1, 4)
            if is_test and (camera != view % 4 or view > 12):
                continue
            path, w, h = gc6d_image(source, cache, scene, k)
            items.append((f'{scene:06d}_{k:06d}', path,
                          [(c, x / w, y / h, (x + bw) / w, (y + bh) / h) for c, x, y, bw, bh in boxes[k]]))
        return items
    with ThreadPoolExecutor(16) as pool:
        items = dict(zip(train + test, pool.map(lambda s: scene_items(s, s in test), train + test)))
    names = [f'obj_{i:06d}' for i in range(1, 201)]
    for n in task_counts:
        root = os.path.join(out, f'gc6d_inc{n}')
        chunks = [c.tolist() for c in np.array_split(order, n)]
        for t, chunk in enumerate(chunks, 1):
            for scene in chunk:
                for stem, path, boxes in items[scene]:
                    write_label(root, 'train', f'run{t}__color_{stem}', path, boxes)
        for scene in test:
            for stem, path, boxes in items[scene]:
                write_label(root, 'test', f'run0__color_{stem}', path, boxes)
        write_meta(root, names, dict(seed=seed, unit='scene', tasks=chunks, test_scenes=test))
        print(f'gc6d_inc{n}: {n} tasks of {len(chunks[0])} scenes')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['core50', 'gc6d'])
    p.add_argument('source')
    p.add_argument('--out', default='data/yolo_protocols')
    p.add_argument('--tasks', nargs='+', type=int, default=[10, 20, 50, 100])
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    dict(core50=core50, gc6d=gc6d)[a.dataset](os.path.expanduser(a.source), a.out, a.tasks, a.seed)
