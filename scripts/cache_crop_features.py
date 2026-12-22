"""Unit ViT crop features of labelled boxes, stored once for offline tests: logs/novelty/cache/<dataset>.pt

train: at most --per-class boxes per class, task and stream (random images); test: boxes of all test images, or of --test-images.
group is the recording: CORe50 session, GC6D scene.
"""
import argparse
import json
import os
import re
import sys

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True)
p.add_argument('--device', default='1')
p.add_argument('--per-class', type=int, default=150)
p.add_argument('--test-images', type=int)
p.add_argument('--workers', type=int, default=6)
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = ['x', '--dataset', args.dataset, '--device', args.device, '--workers', str(args.workers), '--memory-gb', '3']

import numpy as np
import torch

from scripts.novelty_cones import CropEncoder, DataManager, encode


def group(path):
    name = os.path.basename(path).split('__color_')[1]
    return int(name.split('_')[1]) if args.dataset == 'core50' else int(name.split('_')[0])


def pack(encoder, items, task):
    items = [(q, b) for q, b in items if b]
    x = encode(encoder, [(q, [v[1:] for v in b]) for q, b in items]).float()
    rows = [(v[0], task, group(q), i) for i, (q, b) in enumerate(items) for v in b]
    return x, torch.tensor(rows)


with open(f'logs/yolo26n/{args.dataset}/inc10/crop_classifier/seed0/results.json') as f:
    settings = json.load(f)['settings']
data, rng = DataManager(dict(settings, max_train=None, max_test=None)), np.random.default_rng(0)
encoder, out = CropEncoder(settings['encoder'], settings['crop_padding']), []
for t in range(data.nb_tasks):
    count, items = {}, []
    source = data.task_images(t)[0]
    for i in rng.permutation(len(source)):
        path, boxes = source[i]
        keep = []
        for b in boxes:
            if count.get(b[0], 0) < args.per_class:
                count[b[0]] = count.get(b[0], 0) + 1
                keep.append(b)
        items.append((path, keep))
    out.append(pack(encoder, items, t))
    print('task', t + 1, len(out[-1][0]), flush=True)
test = data.test
if args.test_images and args.test_images < len(test):
    test = [test[i] for i in sorted(rng.choice(len(test), args.test_images, replace=False))]
tx, ty = pack(encoder, test, -1)
torch.save(dict(x=torch.cat([a for a, _ in out]), y=torch.cat([b for _, b in out]), test_x=tx, test_y=ty, tasks=data.tasks, columns=['class', 'task', 'group', 'image']),
           f'logs/novelty/cache/{args.dataset}.pt')
print('saved', sum(len(a) for a, _ in out), len(tx))
