"""Writes the VOC 2007 and CORe50 tasks of the YOLO26 experiments as YOLO datasets.

    python scripts/build_yolo_protocols.py voc data/VOCdevkit/VOC2007 [--splits 10+10 15+5 19+1]
    python scripts/build_yolo_protocols.py core50 data/core50

VOC     as in utils/data.py, but 'difficult' objects are removed from the test labels instead of being ignored.
CORe50  one object per image. ni: eight tasks, the training sessions in order, with all 50 objects in each. nc: five tasks of two
        categories (ten objects). Test sessions 3, 7 and 10. Every 10th training and every 20th test frame is used.
        Needs core50_350x350.zip, core50_train.csv, core50_test.csv and core50_class_names.txt.
Files are named run<task>__color_<image>; run0 is the test set.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def write(root, part, name, boxes, save_image):
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(root, part, d), exist_ok=True)
    image = os.path.join(root, part, 'images', f'{name}.jpg')
    if not os.path.exists(image):
        save_image(image)
    with open(os.path.join(root, part, 'labels', f'{name}.txt'), 'w') as f:
        for c, (x1, y1, x2, y2) in boxes:
            f.write(f'{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n')


def write_names(root, names):
    with open(os.path.join(root, 'data.yaml'), 'w') as f:
        f.write(f'names: {json.dumps(names)}\n')


def voc(source, out, splits):
    from utils.data import VOC2007, task_sizes
    data = VOC2007(source)
    boxes = {i: [(c, b) for c, b, difficult in a if not difficult] for i, a in data.annotations.items()}
    for split in splits:
        root, first = os.path.join(out, f'voc_{split}'), 0
        for t, n in enumerate(task_sizes(split, len(data.classes)), 1):
            for i in data.train_ids:
                chosen = [b for b in boxes[i] if first <= b[0] < first + n]
                if chosen:
                    write(root, 'train', f'run{t}__color_{i}', chosen, lambda to: shutil.copyfile(data.path(i), to))
            first += n
        for i in data.test_ids:
            write(root, 'test', f'run0__color_{i}', boxes[i], lambda to: shutil.copyfile(data.path(i), to))
        write_names(root, data.classes)


def core50(source, out, _):
    sessions = [1, 2, 4, 5, 6, 8, 9, 11]
    with open(os.path.join(source, 'core50_class_names.txt')) as f:
        names = f.read().split()
    with zipfile.ZipFile(os.path.join(source, 'core50_350x350.zip')) as z:
        member = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if n.endswith(('.png', '.jpg'))}
        for part, step in (('train', 10), ('test', 20)):
            with open(os.path.join(source, f'core50_{part}.csv')) as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                stem = os.path.splitext(r['Filename'])[0]
                _, session, _, frame = stem.split('_')
                if int(frame) % step:
                    continue
                c, (w, h) = int(r['class']) - 1, (float(r['width']), float(r['height']))
                box = [(c, [float(r[k]) / s for k, s in (('xmin', w), ('ymin', h), ('xmax', w), ('ymax', h))])]
                for kind in ('ni', 'nc'):
                    task = 0 if part == 'test' else sessions.index(int(session)) + 1 if kind == 'ni' else c // 10 + 1

                    def save(to):
                        with open(to, 'wb') as f:
                            f.write(z.read(member[stem]))
                    write(os.path.join(out, f'core50_{kind}'), part, f'run{task}__color_{stem}', box, save)
    for kind in ('ni', 'nc'):
        write_names(os.path.join(out, f'core50_{kind}'), names)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['voc', 'core50'])
    p.add_argument('source')
    p.add_argument('--out', default='data/yolo_protocols')
    p.add_argument('--splits', nargs='+', default=['10+10', '15+5', '19+1'])
    a = p.parse_args()
    dict(voc=voc, core50=core50)[a.dataset](a.source, a.out, a.splits)
