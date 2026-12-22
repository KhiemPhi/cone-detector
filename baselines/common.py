"""Task loop shared by the baseline adapters: same tasks (yolo/data.py), scores (yolo/evaluation.py) and result files as main_yolo.py.

Classes are renumbered in order of arrival, because the released codes assume that each task adds the next block of class indices.
A finished task is saved, and a restarted run continues after it.
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLONES = os.path.expanduser('~/research/repos/baselines')
sys.path.insert(0, ROOT)
from yolo.data import DataManager
from yolo.protocol_scores import learned, step_scores


def parser(method, batch_size, epochs, first_epochs):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=['core50', 'gc6d', 'instrument28', 'lab', 'master'])
    p.add_argument('--split', default='inc10')
    p.add_argument('--device', default='0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--image-size', type=int, default=640, help='longer side')
    p.add_argument('--batch-size', type=int, default=batch_size)
    p.add_argument('--first-epochs', type=int, default=first_epochs)
    p.add_argument('--epochs', type=int, default=epochs)
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--prefix', default=method)
    p.add_argument('--held-out', action='store_true', help='score on the held-out training images of the trained tasks, not on the test images')
    p.add_argument('--memory-gb', type=float, help='limit of GPU memory, to share a GPU')
    p.add_argument('--max-tasks', type=int)
    p.add_argument('--max-train', type=int)
    p.add_argument('--max-test', type=int)
    return p


def setup(args, method):
    """log directory, data, order (new index -> class index of the DataManager), rank (its inverse)"""
    out = os.path.join(ROOT, 'logs', 'baselines', args.dataset, args.split, args.prefix, f'seed{args.seed}')
    os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s => %(message)s', force=True,
                        handlers=[logging.FileHandler(os.path.join(out, 'train.log')), logging.StreamHandler(sys.stdout)])
    args.method, args.data_path = method, os.path.join(ROOT, 'data', 'yolo_protocols', f'{args.dataset}_{args.split}')
    data = DataManager(vars(args))
    args.max_tasks = min(data.nb_tasks, args.max_tasks or data.nb_tasks)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(args.memory_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    if args.held_out:
        data.test = sum((data.task_images(t)[1] for t in range(args.max_tasks)), [])[:args.max_test]
        data.ground_truth = [np.array(boxes, float).reshape(-1, 5) for _, boxes in data.test]
    order = np.array(sum(data.tasks, []))
    assert len(order) == len(data.classes)
    logging.info(f'{vars(args)}\nimages {data.n_images}, {len(data.classes)} classes, {data.nb_tasks} tasks')
    return out, data, order, {int(c): i for i, c in enumerate(order)}


def run(args, out, data, train, predict, state, load):
    """train(t, n_old, n_seen); predict(n_seen) -> per image [class, x1, y1, x2, y2 (relative), score], classes of the DataManager;
    state() -> what the next task needs, load(state, t) restores it"""
    result = dict(settings=dict(vars(args)), classes=data.classes, tasks=data.tasks, images=data.n_images, steps=[])
    checkpoint = os.path.join(out, 'last.pt')
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        free = {'max_tasks', 'device', 'memory_gb', 'num_workers'}   # may change between runs
        assert all(saved['settings'].get(k) == v for k, v in vars(args).items() if k not in free), 'settings differ from those of the checkpoint'
        result['steps'] = saved['steps']
        load(saved['state'], len(saved['steps']))
        logging.info(f"resumed after task {len(saved['steps'])}")
    for t in range(len(result['steps']), args.max_tasks):
        start, n_old, n_seen = time.time(), len(data.seen(t - 1)) if t else 0, len(data.seen(t))
        torch.manual_seed(args.seed + t)
        np.random.seed(args.seed + t)
        logging.info(f'task {t + 1}: {len(data.task_images(t)[0])} images, {n_old} earlier and {n_seen - n_old} new classes')
        train(t, n_old, n_seen)
        trained = time.time()
        step = dict(detector=step_scores(predict(n_seen), data, t), train_minutes=round((trained - start) / 60, 1))
        if not args.held_out:
            step['learned'] = learned(data, t, lambda: predict(n_seen))
            logging.info(f"  current task, held-out images: {step['learned']}")
        step['minutes'] = round((time.time() - start) / 60, 1)
        result['steps'].append(step)
        logging.info(f"task {t + 1}: detector {step['detector']['mAP50']:.2f}, by task {step['detector']['mAP50_by_task']} "
                     f"({step['minutes']} min, training {step['train_minutes']}, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)")
        torch.save(dict(state=state(), steps=result['steps'], settings=dict(vars(args))), checkpoint + '.tmp')
        os.replace(checkpoint + '.tmp', checkpoint)
        with open(os.path.join(out, 'results.json'), 'w') as f:
            json.dump(result, f, indent=1)
