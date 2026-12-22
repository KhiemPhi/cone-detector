"""Adds the last task of a protocol to a finished run: python main_add_dataset.py --config configs/yolo26n/add_surgery_<method>.json

The config names the finished run ("continue_from"). Its detector and scores are taken over, only the last task is trained and scored.
  plain            the class layer grows: trained weights of the earlier classes are kept, the columns of the new ones start as in a new model
  crop_classifier  the class memory, which is not saved by main_yolo.py, is written again task by task from the same training boxes
Crop features of training boxes are kept in logs/features/. Crops are cut by several workers; same crops and network as yolo/crop_memory.py.
  --check  no training: rebuilds the state of the finished run and compares it with the recorded scores
"""
import json
import logging
import os
import sys
import time

from main_yolo import load_settings

CHECK = '--check' in sys.argv
settings = load_settings([a for a in sys.argv[1:] if a != '--check'])
os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])

import numpy as np
import torch
from PIL import Image

from utils.toolkit import seed_all
from yolo import crop_memory, learners, protocol_scores
from yolo.data import DataManager

protocol_scores.MASTER = settings['split'].split('-')
learners.Plain.score = lambda self, predictions: protocol_scores.step_scores(predictions, self.data, self.t)


class Crops(torch.utils.data.Dataset):
    def __init__(self, items, padding):
        self.items, self.padding = items, padding

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        (W, H), out = im.size, []
        for x1, y1, x2, y2 in boxes:
            dx, dy = self.padding * (x2 - x1), self.padding * (y2 - y1)
            x1, y1, x2, y2 = max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + dy)
            left, top = int(x1 * W), int(y1 * H)
            out.append(torch.from_numpy(np.array(im.crop((left, top, max(int(x2 * W), left + 2), max(int(y2 * H), top + 2))).resize((224, 224)))).permute(2, 0, 1))
        return torch.stack(out)


class ParallelEncoder(crop_memory.CropEncoder):
    @torch.no_grad()
    def __call__(self, items):
        items, out = [x for x in items if len(x[1])], []
        if not items:
            return torch.zeros(0, self.dim, dtype=torch.double)
        for x in torch.utils.data.DataLoader(Crops(items, self.padding), 4, num_workers=settings.get('crop_workers', 8), collate_fn=torch.cat):
            out += [self.net((p.cuda().float() / 255 - .5) / .5).double().cpu() for p in x.split(128)]
        return torch.cat(out)


crop_memory.CropEncoder = ParallelEncoder


def remember(learner, t):
    """writes task t into the class memory"""
    items = [x for x in learner.data.task_images(t)[0] if x[1]]
    file = os.path.join('logs', 'features', f"{settings['split']}_task{t + 1}.pt")
    if not os.path.exists(file):
        os.makedirs(os.path.dirname(file), exist_ok=True)
        x = learner.encoder([(p, [b[1:] for b in boxes]) for p, boxes in items]).float()
        torch.save(x, file + '.tmp')
        os.replace(file + '.tmp', file)
    x, y = torch.load(file), np.array([b[0] for _, boxes in items for b in boxes])
    assert len(x) == len(y)
    learner.memory.write(x, y)
    logging.info(f'task {t + 1}: {len(x)} boxes in the class memory')


def grow(weights, n_classes, out):
    """checkpoint with n_classes: earlier columns kept, new ones as in a new model"""
    from ultralytics.nn.tasks import DetectionModel
    c = torch.load(weights, map_location='cpu', weights_only=False)
    old = c['model'].float()
    new = DetectionModel(dict(old.yaml, nc=n_classes), ch=3, nc=n_classes, verbose=False)
    state, grown = new.state_dict(), []
    for k, v in old.state_dict().items():
        if v.shape == state[k].shape:
            state[k] = v
        else:
            assert v.shape[1:] == state[k].shape[1:] and len(state[k]) == n_classes, k
            state[k] = torch.cat([v, state[k][len(v):].to(v.dtype)])
            grown.append(k)
    new.load_state_dict(state)
    new.names, new.args = {i: str(i) for i in range(n_classes)}, old.args
    c['model'] = new.half()
    torch.save(c, out)
    logging.info(f'class layer grown to {n_classes}: {len(grown)} tensors')


def main():
    args = dict(settings, current_seed=settings['seed'][0])
    args['log_dir'] = os.path.join('logs', 'yolo26n', args['dataset'], args['split'], args['prefix'] + ('_check' if CHECK else ''), f"seed{args['current_seed']}")
    os.makedirs(args['log_dir'], exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(filename)s] => %(message)s', force=True,
                        handlers=[logging.FileHandler(os.path.join(args['log_dir'], 'train.log')), logging.StreamHandler(sys.stdout)])
    seed_all(args['current_seed'])
    start, data = time.time(), DataManager(args)
    with open(os.path.join(args['continue_from'], 'results.json')) as f:
        before = json.load(f)
    n = len(before['steps'])
    assert n == data.nb_tasks - 1 and before['tasks'] == data.tasks[:n] and before['classes'] == data.classes[:len(before['classes'])], 'the finished run had other tasks'
    logging.info(f'{args}\nimages {data.n_images}, {len(data.classes)} classes, {data.nb_tasks} tasks')
    learner = learners.LEARNERS[args['method']](args, data)
    weights = os.path.abspath(os.path.join(args['continue_from'], 'runs', f'task{n}', 'weights', 'last.pt'))
    learner.t, learner.weights = n - 1, weights
    if args['method'] == 'plain':
        learner.weights = os.path.abspath(os.path.join(args['log_dir'], 'grown.pt'))
        grow(weights, len(data.classes), learner.weights)
    if CHECK:
        keep = [i for i, (p, _) in enumerate(data.test) if '__color_hand_' in p]
        data.test, data.ground_truth = [data.test[i] for i in keep], [data.ground_truth[i] for i in keep]
        learner.model = learners.YOLO(learner.weights)
    if args['method'] == 'crop_classifier':
        for t in range(n):
            remember(learner, t)
        learner.memory.write, write = lambda *_: None, learner.memory.write
    if CHECK:
        learner.train_items = []
        if args['method'] == 'plain':
            found = learners.predict(learner.model, data.test, args, data.seen(n - 1))
        else:
            from yolo.crop_memory import name_boxes
            boxes, seen = learners.predict(learner.model, data.test, args), data.seen(n - 1)
            p = learner.memory.probabilities(learner.encoder([(path, f[:, 1:5]) for (path, _), f in zip(data.test, boxes)]), seen)
            found = name_boxes(boxes, p['fused'], seen)
        present = sorted({int(c) for g in data.ground_truth for c in g[:, 0]})
        new, last = learners.score(found, data.ground_truth, [present])['mAP50'], before['steps'][-1]
        logging.info(f"CHECK {args['method']}: lab {new}, recorded {(last.get('fused') or last['detector'])['by_dataset']['hand']}")
        return
    learner.incremental_train()
    if args['method'] == 'crop_classifier':                            # cached features of the new task, then scoring without a second write
        learner.memory.write = write
        remember(learner, n)
        learner.memory.write, learner.train_items = lambda *_: None, []
    step = learner.eval_task()
    logging.info(f'task {n + 1}: ' + ', '.join(f"{k} {v['mAP50']:.2f} (datasets {v.get('dataset_mean')}, {v.get('by_dataset')})" for k, v in step.items()))
    with open(os.path.join(args['log_dir'], 'results.json'), 'w') as f:
        json.dump(dict(settings=args, classes=data.classes, tasks=data.tasks, images=data.n_images, steps=before['steps'] + [step], minutes=round((time.time() - start) / 60, 1)), f, indent=1)


if __name__ == '__main__':
    if settings.get('train'):
        from main_finetune import fix_optimizer
        fix_optimizer(settings['train'])
    main()
