"""Grades finished crop_classifier runs again with YOLO26n features in place of the ViT. No training.

    python scripts/grade_yolo_features.py core50|gc6d|stream [--features detector frozen transported refreshed] [--device 0]
                                          [--max-test n] [--max-tasks n] [--max-train n]

Detectors (so also the boxes), class memory, readouts and scores are those of the finished run. Only the features change:
  detector  P3-P5 neck features (448-d, RoIAlign mean per level) of the run's own box detector. Task t is written with the detector
            after task t and read later with newer detectors, as in a real stream: the memory can go stale. No second network.
  frozen    yolo26n-cls.pt (ImageNet-1k, never trained here), pooled 1280-d features of the same padded 224 x 224 crops as the ViT.
  transported  as detector, but after every task a ridge map from the previous to the current detector (as in yolo/class_memory.py,
            fitted on unit features of the same regions in images of the current task) moves class means, cone rays and scatter.
            No old images are used.
  refreshed  upper limit for any transport, not a method: all earlier training boxes are written again with the current detector.
boxes_only must repeat the recorded value. Out: logs/yolo_features/<stream>.json, detections in logs/yolo_features/<stream>_boxes_task<t>.pt
"""
import argparse
import json
import logging
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('stream', choices=['core50', 'gc6d', 'stream'])
p.add_argument('--features', nargs='+', default=['detector', 'frozen', 'transported'], choices=['detector', 'frozen', 'transported', 'refreshed'])
p.add_argument('--tag', default='')
p.add_argument('--device', default='0')
p.add_argument('--workers', type=int, default=5)
p.add_argument('--max-test', type=int)
p.add_argument('--max-train', type=int)
p.add_argument('--max-tasks', type=int)
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.device
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.2)
from yolo import protocol_scores
from yolo.crop_memory import CropMemory, name_boxes
from yolo.data import DataManager
from yolo.detector import Neck, predict
from yolo.evaluation import score

SIZE, PADDING, RAYS = dict(image_size=640), .1, 8
RUN = 'logs/yolo26n/%s/crop_classifier/seed0'
if a.stream == 'stream':
    split = 'hand-core50-gc6d-instrument28'
    protocol_scores.MASTER = split.split('-')
    data = DataManager(dict(dataset='master', split=split, data_path=f'data/yolo_protocols/master_{split}'))
    final = RUN % f'master/{split}'
    runs = [RUN % 'sequence/hand-core50-gc6d'] * 3 + [final]
else:
    data = DataManager(dict(dataset=a.stream, split='inc10', data_path=f'data/yolo_protocols/{a.stream}_inc10'))
    final = RUN % f'{a.stream}/inc10'
    runs = [final] * data.nb_tasks
with open(os.path.join(final, 'results.json')) as f:
    recorded = json.load(f)
assert recorded['tasks'] == data.tasks and recorded['classes'] == data.classes
full = not (a.max_test or a.max_train or a.max_tasks)
OUT = 'logs/yolo_features' if full else 'logs/yolo_features/trial'
os.makedirs(OUT, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s => %(message)s', force=True)


class Crops(torch.utils.data.Dataset):
    """cut as in yolo/crop_memory.py"""
    def __init__(self, items):
        self.items = [x for x in items if len(x[1])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        (W, H), out = im.size, []
        for x1, y1, x2, y2 in boxes:
            dx, dy = PADDING * (x2 - x1), PADDING * (y2 - y1)
            x1, y1, x2, y2 = max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + dy)
            left, top = int(x1 * W), int(y1 * H)
            out.append(torch.from_numpy(np.array(im.crop((left, top, max(int(x2 * W), left + 2), max(int(y2 * H), top + 2))).resize((224, 224)))).permute(2, 0, 1))
        return torch.stack(out)


class Frozen:
    dim = 1280

    def __init__(self):
        self.net = YOLO('yolo26n-cls.pt').model.float().cuda().eval()
        self.net.model[-1].linear.register_forward_pre_hook(lambda _, x: setattr(self, 'x', x[0]))

    @torch.no_grad()
    def __call__(self, items, _):
        out = []
        for x in torch.utils.data.DataLoader(Crops(items), 4, num_workers=a.workers, collate_fn=torch.cat):
            for part in x.split(512):
                self.net(part.cuda().float() / 255)
                out.append(self.x.cpu())
        return torch.cat(out) if out else torch.zeros(0, self.dim)


class Own:
    dim = 448

    def __call__(self, items, weights):
        out = []
        with Neck(YOLO(weights), 640) as neck:
            for path, boxes in items:
                if len(boxes):
                    out.append(neck(path, boxes)[0].cpu())
        return torch.cat(out) if out else torch.zeros(0, self.dim)


MAP_IMAGES, MAP_PROPOSALS, RIDGE = 600, 32, .1            # as in yolo/class_memory.py
unit = lambda x: torch.nn.functional.normalize(x.double(), dim=1)


def spread(items, n):
    return [items[i] for i in np.linspace(0, len(items) - 1, min(n, len(items))).astype(int)]


def pairs(items, old_weights, weights):
    """unit features of the same regions (labels and proposals) in the old and the new detector"""
    before, after = [], []
    with Neck(YOLO(weights), 640) as new, Neck(YOLO(old_weights), 640) as old:
        for path, boxes in items:
            x, b = new(path, [b[1:] for b in boxes], MAP_PROPOSALS)
            if len(b):
                after.append(x.cpu())
                before.append(old(path, b.cpu().numpy())[0].cpu())
    return unit(torch.cat(before)), unit(torch.cat(after))


def transport(m, items, held_out, old_weights, weights):
    before, after = pairs(spread(items, MAP_IMAGES), old_weights, weights)
    ma, mb = before.mean(0), after.mean(0)
    x, y = before - ma, after - mb
    gram = x.T @ x
    ridge = RIDGE * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype)
    A = torch.linalg.solve(gram + ridge, x.T @ y + ridge)
    shift = mb - ma @ A
    before, after = pairs(spread(held_out, 100), old_weights, weights)
    total = (after - after.mean(0)).pow(2).sum()
    fit = {k: round(float(1 - (v - after).pow(2).sum() / total), 3) for k, v in (('moved', before @ A + shift), ('not_moved', before))}
    m.means = {c: v @ A + shift for c, v in m.means.items()}
    m.rays = {c: (torch.from_numpy(np.asarray(v)).double() @ A + shift).numpy() for c, v in m.rays.items()}
    m.scatter = A.T @ m.scatter @ A
    return fit


dims = dict(detector=448, frozen=1280, transported=448, refreshed=448)
own, frozen, previous, past = Own(), Frozen() if 'frozen' in a.features else None, None, []
memory = {k: CropMemory(dims[k], RAYS) for k in a.features}
all_test, all_truth, steps = data.test, data.ground_truth, []
for t in range(min(data.nb_tasks, a.max_tasks or data.nb_tasks)):
    start, seen = time.time(), data.seen(t)
    weights = os.path.abspath(os.path.join(runs[t], 'runs', f'task{t + 1}', 'weights', 'last.pt'))
    keep = list(range(len(all_test)))
    if a.stream == 'stream' and t < 3:            # the finished three-dataset run had no surgical test images
        keep = [i for i in keep if '__color_instrument28_' not in all_test[i][0]]
    keep = keep[:a.max_test]
    data.test, data.ground_truth = [all_test[i] for i in keep], [all_truth[i] for i in keep]
    items = [x for x in data.task_images(t)[0] if x[1]][:a.max_train]
    crops, labels = [(q, [b[1:] for b in boxes]) for q, boxes in items], np.array([b[0] for _, boxes in items for b in boxes])
    saved = os.path.join(OUT, f'{a.stream}_boxes_task{t + 1}.pt')
    if full and os.path.exists(saved):
        found = torch.load(saved, weights_only=False)
        assert len(found) == len(data.test)
    else:
        found = predict(YOLO(weights), data.test, SIZE)
        torch.save(found, saved + f'.{os.getpid()}')
        os.replace(saved + f'.{os.getpid()}', saved)
    queries = [(q, f[:, 1:5]) for (q, _), f in zip(data.test, found)]
    objects = [np.c_[np.zeros(len(g)), g[:, 1:]] for g in (g[np.isin(g[:, 0], seen)] for g in data.ground_truth)]
    step = dict(boxes_only=score(found, objects, [[0]])['mAP50'], recorded={k: v['mAP50'] for k, v in recorded['steps'][t].items()})
    if full:
        assert abs(step['boxes_only'] - step['recorded']['boxes_only']) < .5, step
    feats = {}
    if set(a.features) - {'frozen'}:
        feats['own'] = own(crops, weights), own(queries, weights)
    if frozen:
        feats['frozen'] = frozen(crops, weights), frozen(queries, weights)
    for k in a.features:
        x, q = feats['frozen' if k == 'frozen' else 'own']
        assert len(x) == len(labels) and len(q) == sum(map(len, found)) and torch.isfinite(x).all()
        if k == 'transported' and previous:
            step['fit'] = transport(memory[k], items, [v for v in data.task_images(t)[1] if v[1]], previous, weights)
        if k == 'refreshed':
            memory[k] = CropMemory(dims[k], RAYS)
            for old_crops, old_labels in past:
                memory[k].write(own(old_crops, weights), old_labels)
        memory[k].write(x, labels)
        known = [c for c in seen if c in memory[k].means]
        assert not full or known == list(seen)
        step[k] = {r: protocol_scores.step_scores(name_boxes(found, v, known), data, t) for r, v in memory[k].probabilities(q, known).items()}
    previous = weights
    past.append((crops, labels))
    steps.append(step)
    logging.info(f"task {t + 1}: {sum(map(len, found))} boxes, boxes only {step['boxes_only']} (recorded {step['recorded']['boxes_only']}), ViT {step['recorded']['fused']} | "
                 + ' | '.join(f'{k} ' + ', '.join(f"{r} {v['mAP50']}" + (f" mean {v['dataset_mean']} {v['by_dataset']}" if 'dataset_mean' in v else '') for r, v in step[k].items()) for k in a.features) + f" | map {step.get('fit')}"
                 + f' ({(time.time() - start) / 60:.1f} min)')
    with open(os.path.join(OUT, f'{a.stream}{a.tag}.json'), 'w') as f:
        json.dump(dict(steps=steps), f, indent=1)
