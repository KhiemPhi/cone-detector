"""As cache_crop_features.py, for the hand camera (task 1 of the three-dataset stream) and the surgical instruments: all labelled boxes.

    python scripts/cache_stream_features.py hand|instrument28 [gpu]  ->  logs/novelty/cache/<dataset>.pt
group is the recording: instruments: video number; hand camera: blocks of 20 consecutive file names (its recordings are not marked).
"""
import os
import re
import sys

name, device = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '1'
os.environ['CUDA_VISIBLE_DEVICES'] = device
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = ['x', '--dataset', 'core50', '--device', device, '--workers', '6', '--memory-gb', '3']

import torch

from scripts.novelty_cones import CropEncoder, DataManager, encode

hand = name == 'hand'
data = DataManager(dict(dataset='sequence' if hand else name, split='hand-core50-gc6d' if hand else 'inc7',
                        data_path='data/yolo_protocols/' + ('seq_hand_core50_gc6d' if hand else 'instrument28_inc7')))
encoder = CropEncoder('vit_base_patch16_224.augreg_in21k', .1)


def pack(items, task):
    items = sorted([(q, b) for q, b in items if b])
    x = encode(encoder, [(q, [v[1:] for v in b]) for q, b in items]).float()
    group = [i // 20 if hand else int(re.search(r'_(\d+)_\d+\.\w+$', q).group(1)) for i, (q, _) in enumerate(items)]
    return x, torch.tensor([(v[0], task, g, i) for i, ((q, b), g) in enumerate(zip(items, group)) for v in b])


tasks = [0] if hand else range(data.nb_tasks)
out = [pack(sum(data.task_images(t), []), t) for t in tasks]                       # with the held-out tenth
tx, ty = pack([(q, b) for q, b in data.test if not hand or '__color_hand_' in q], -1)
torch.save(dict(x=torch.cat([a for a, _ in out]), y=torch.cat([b for _, b in out]), test_x=tx, test_y=ty, tasks=data.tasks[:len(tasks)], classes=data.classes,
                columns=['class', 'task', 'group', 'image']), f'logs/novelty/cache/{name}.pt')
print(name, sum(len(a) for a, _ in out), len(tx), len(ty[:, 0].unique()), 'classes')
