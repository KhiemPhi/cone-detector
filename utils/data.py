"""Class-incremental protocols on PASCAL VOC 2007 and COCO 2017, built in memory from the official annotations.

Task t sees every training image that has an object of its classes, with the labels of those classes only. Objects of all
other classes stay unlabelled. Every tenth image of a task is held out (temperature of the class memory), never trained on.
A box is (class, x1, y1, x2, y2), relative to the image size.
"""
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

VOC_CLASSES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
               'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']


def task_sizes(split, n_classes):
    """'10+10' -> [10, 10]; '10-5' -> [10, 5, 5]: first task, then steps of equal size; 'joint' -> all classes at once"""
    if split == 'joint':
        return [n_classes]
    if '+' in split:
        sizes = [int(s) for s in split.split('+')]
    else:
        first, step = (int(s) for s in split.split('-'))
        sizes = [first] + [step] * ((n_classes - first) // step)
    if sum(sizes) != n_classes:
        raise ValueError(f'split {split} does not cover {n_classes} classes')
    return sizes


def _rounded(c, b):
    """box as stored in a YOLO label file (centre and size, six decimals)"""
    cx, cy, w, h = (float(f'{v:.6f}') for v in ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]))
    return (c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class VOC2007:
    """trainval for training, test for evaluation. An annotation is (class, box, difficult)."""

    def __init__(self, root):
        self.root, self.classes = root, VOC_CLASSES
        self.train_ids, self.test_ids = (self._ids(s) for s in ('trainval', 'test'))
        self.annotations = {i: self._read(i) for i in self.train_ids + self.test_ids}

    def _ids(self, name):
        with open(os.path.join(self.root, 'ImageSets', 'Main', f'{name}.txt')) as f:
            return sorted(f.read().split())

    def _read(self, i):
        r = ET.parse(os.path.join(self.root, 'Annotations', f'{i}.xml')).getroot()
        w, h = (float(r.find(f'size/{k}').text) for k in ('width', 'height'))
        return [(VOC_CLASSES.index(o.find('name').text),
                 [float(o.find('bndbox').find(k).text) / s for k, s in (('xmin', w), ('ymin', h), ('xmax', w), ('ymax', h))],
                 int(o.find('difficult').text)) for o in r.iter('object')]

    def path(self, i):
        return os.path.join(self.root, 'JPEGImages', f'{i}.jpg')


class COCO2017:
    """train2017 for training, val2017 for evaluation; classes in category-id order. Crowd boxes take the 'difficult' flag."""

    def __init__(self, root):
        self.root, self.annotations, self.paths = root, {}, {}
        self.gt_file = os.path.join(root, 'annotations', 'instances_val2017.json')
        self.train_ids = self._load('train2017')
        self.test_ids = self._load('val2017')

    def _load(self, name):
        with open(os.path.join(self.root, 'annotations', f'instances_{name}.json')) as f:
            d = json.load(f)
        self.category_ids = sorted(c['id'] for c in d['categories'])
        col = {k: i for i, k in enumerate(self.category_ids)}
        label = {c['id']: c['name'] for c in d['categories']}
        self.classes = [label[k] for k in self.category_ids]
        size = {}
        for im in d['images']:
            size[im['id']] = (im['width'], im['height'])
            self.annotations[im['id']] = []
            self.paths[im['id']] = os.path.join(self.root, name, im['file_name'])
        for a in d['annotations']:
            (w, h), (x, y, bw, bh) = size[a['image_id']], a['bbox']
            if bw >= 1 and bh >= 1:
                self.annotations[a['image_id']].append((col[a['category_id']], [x / w, y / h, (x + bw) / w, (y + bh) / h], int(a['iscrowd'])))
        return sorted(size)

    def path(self, i):
        return self.paths[i]


class DataManager:
    def __init__(self, args):
        self.source = {'voc2007': VOC2007, 'coco2017': COCO2017}[args['dataset']](args['data_path'])
        self.classes = self.source.classes
        bounds = np.cumsum([0] + task_sizes(args['split'], len(self.classes)))
        self.tasks = [list(range(int(a), int(b))) for a, b in zip(bounds[:-1], bounds[1:])]
        self.nb_tasks = len(self.tasks)
        self.max_train = args.get('max_train')
        self.test_ids = self.source.test_ids[:args.get('max_test')]
        self.test_paths = [self.source.path(i) for i in self.test_ids]
        self.ground_truth = []
        for i in self.test_ids:
            a = self.source.annotations[i]
            self.ground_truth.append((np.array([c for c, _, _ in a]), np.array([b for _, b, _ in a]).reshape(-1, 4), np.array([bool(d) for *_, d in a], dtype=bool)))

    def task_images(self, t):
        """(training images, held-out images) of task t: lists of (path, boxes of this task's classes)"""
        classes, items = set(self.tasks[t]), []
        for i in self.source.train_ids:
            boxes = [_rounded(c, b) for c, b, difficult in self.source.annotations[i] if c in classes and not difficult]
            if boxes:
                items.append((self.source.path(i), boxes))
        return [x for k, x in enumerate(items) if k % 10 != 9][:self.max_train], items[9::10]


class DetectionDataset(torch.utils.data.Dataset):
    """images with a random horizontal flip; also returns the image index and whether it was flipped"""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        w, h = im.size
        x = TF.to_tensor(im)
        b = torch.tensor([[x1 * w, y1 * h, x2 * w, y2 * h] for _, x1, y1, x2, y2 in boxes], dtype=torch.float32).reshape(-1, 4)
        c = torch.tensor([int(k) + 1 for k, *_ in boxes], dtype=torch.int64)   # 0 is background
        flip = bool(torch.rand(1) < .5)
        if flip:
            x = x.flip(-1)
            b = b[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
        keep = (b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1)
        return x, dict(boxes=b[keep], labels=c[keep], index=torch.tensor(i), flip=torch.tensor(flip))


class AspectRatioBatches(torch.utils.data.Sampler):
    """batches of landscape or of portrait images, reshuffled every epoch"""

    def __init__(self, items, batch_size):
        self.bs = batch_size
        land = []
        for path, _ in items:
            with Image.open(path) as im:
                land.append(im.size[0] >= im.size[1])
        self.land = np.array(land)

    def __len__(self):
        return sum(int((self.land == g).sum()) // self.bs for g in (0, 1))

    def __iter__(self):
        batches = []
        for g in (0, 1):
            ix = np.random.permutation(np.where(self.land == g)[0])
            batches += [ix[i:i + self.bs].tolist() for i in range(0, len(ix) - self.bs + 1, self.bs)]
        return iter([batches[i] for i in np.random.permutation(len(batches))])


def loader(items, batch_size, workers):
    return torch.utils.data.DataLoader(DetectionDataset(items), batch_sampler=AspectRatioBatches(items, batch_size), num_workers=workers,
                                       collate_fn=lambda z: tuple(zip(*z)))
