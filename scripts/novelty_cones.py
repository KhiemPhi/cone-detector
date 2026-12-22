"""Do boxes of a class that was never trained on fall outside the cones of the past classes?  Offline test on finished crop_classifier runs.

    python scripts/novelty_cones.py --dataset core50 --device 1

After every task t the memory holds tasks 1..t (training boxes, at most --per-class per class and task). Queries are boxes of
  next   held-out images of task t+1: returning classes against classes that are new in task t+1
  test   test images: classes seen so far against classes of later tasks
once with the labelled boxes and once with the proposals of the detector after task t (matched at IoU >= .5; unmatched = background).
Scores (higher = more novel)
  angle        angle to the nearest ray
  cone         the same divided by the opening of that cone (95 % of the training boxes of the class are inside)
  maha_mean    Mahalanobis distance to the nearest class mean (pooled within-class scatter)
  maha_rays    Mahalanobis distance to the nearest ray
  maha_rel     maha_rays minus the distance to the mean of all classes under the scatter of all features
A box is called new above a threshold that never uses a new class: the 95 % quantile of the score
  same      on held-out boxes of the past tasks (same recordings as the training boxes)
  returning on boxes of known classes when they came back in a later task, scored before the memory was updated with them
"""
import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True, choices=['core50', 'gc6d'])
p.add_argument('--device', default='1')
p.add_argument('--per-class', type=int, default=200)
p.add_argument('--test-images', type=int, default=500)
p.add_argument('--proposal-tasks', type=int, nargs='*', default=[1, 4, 7])
p.add_argument('--confidence', type=float, default=.25)
p.add_argument('--workers', type=int, default=5)
p.add_argument('--memory-gb', type=float, default=4)
p.add_argument('--out', default='logs/novelty')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

from yolo.crop_memory import SHRINKAGE, CropEncoder, CropMemory
from yolo.data import DataManager
from yolo.detector import predict
from yolo.evaluation import box_iou

torch.cuda.set_per_process_memory_fraction(args.memory_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
KEEP = .95


class Crops(torch.utils.data.Dataset):
    """the crops of CropEncoder, one image per item, so that several workers can cut them"""
    def __init__(self, items, padding):
        self.items, self.padding = items, padding

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        W, H, out = *im.size, []
        for x1, y1, x2, y2 in boxes:
            dx, dy = self.padding * (x2 - x1), self.padding * (y2 - y1)
            x1, y1, x2, y2 = max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + dy)
            left, top = int(x1 * W), int(y1 * H)
            crop = im.crop((left, top, max(int(x2 * W), left + 2), max(int(y2 * H), top + 2))).resize((224, 224))
            out.append(torch.from_numpy(np.array(crop)).permute(2, 0, 1))
        return torch.stack(out)


@torch.no_grad()
def encode(encoder, items):
    items = [x for x in items if len(x[1])]
    if not items:
        return torch.zeros(0, encoder.dim, dtype=torch.double)
    out = []
    for x in torch.utils.data.DataLoader(Crops(items, encoder.padding), 8, num_workers=args.workers, collate_fn=torch.cat):
        for part in x.split(128):
            out.append(encoder.net((part.cuda().float() / 255 - .5) / .5).double().cpu())
    return F.normalize(torch.cat(out), dim=1)


def sample(items, limit, rng):
    """at most `limit` boxes per class -> ([(path, boxes)], labels)"""
    count, out, labels = {}, [], []
    for i in rng.permutation(len(items)):
        path, boxes = items[i]
        chosen = []
        for b in boxes:
            if count.get(b[0], 0) < limit:
                count[b[0]] = count.get(b[0], 0) + 1
                chosen.append(b[1:])
                labels.append(b[0])
        if chosen:
            out.append((path, chosen))
    return out, np.array(labels, int)


class Novelty:
    """cones and their openings"""
    def __init__(self, dim, k):
        self.memory, self.opening = CropMemory(dim, k), {}
        self.n, self.sum, self.outer = 0, torch.zeros(dim, dtype=torch.double), torch.zeros(dim, dim, dtype=torch.double)

    def write(self, x, labels):
        self.memory.write(x, labels)
        self.n, self.sum, self.outer = self.n + len(x), self.sum + x.sum(0), self.outer + x.T @ x
        for c in np.unique(labels).tolist():
            a = self.angles(x[torch.from_numpy(labels == c)], c).min(1).values
            self.opening[c] = max(self.opening.get(c, 0.), float(a.quantile(KEEP)), 1e-3)

    def angles(self, q, c):
        return torch.arccos((q @ F.normalize(torch.from_numpy(self.memory.rays[c]), dim=1).T).clamp(-1, 1))

    def scores(self, q):
        m, classes = self.memory, sorted(self.memory.means)

        def precision(S):
            return torch.linalg.inv((1 - SHRINKAGE) * S + SHRINKAGE * S.trace() / len(S) * torch.eye(len(S), dtype=S.dtype))

        def distance(P, centres):
            w = centres @ P
            return ((q @ P) * q).sum(1, keepdim=True) - 2 * q @ w.T + (w * centres).sum(1)
        P = precision(m.scatter / sum(m.counts.values()))
        rays = torch.cat([torch.from_numpy(m.rays[c]) for c in classes])
        angle = torch.stack([self.angles(q, c).min(1).values for c in classes], 1)
        mean = self.sum / self.n
        to_rays, to_all = distance(P, rays).min(1).values, distance(precision(self.outer / self.n - torch.outer(mean, mean)), mean[None])[:, 0]
        return dict(angle=angle.min(1).values.numpy(), cone=(angle / torch.tensor([self.opening[c] for c in classes])).min(1).values.numpy(),
                    maha_mean=distance(P, torch.stack([m.means[c] for c in classes])).min(1).values.numpy(), maha_rays=to_rays.numpy(),
                    maha_rel=(to_rays - to_all).numpy())


def rate(v, limit):
    return round(100 * float((v > limit).mean()), 1) if len(v) else None


def compare(score, new, limits):
    """score per method, new: bool per box; flagged = [new, known] above each threshold"""
    if new.all() or not new.any():
        return None
    return dict(n_known=int((~new).sum()), n_new=int(new.sum()),
                **{k: dict(auroc=round(100 * roc_auc_score(new, v), 1), **{n: [rate(v[new], l[k]), rate(v[~new], l[k])] for n, l in limits.items()})
                   for k, v in score.items()})


def main():
    run = f'logs/yolo26n/{args.dataset}/inc10/crop_classifier/seed0'
    with open(f'{run}/results.json') as f:
        settings = json.load(f)['settings']
    data, rng = DataManager(dict(settings, max_train=None, max_test=None)), np.random.default_rng(0)
    encoder, novelty = CropEncoder(settings['encoder'], settings['crop_padding']), None
    novelty = Novelty(encoder.dim, settings['rays'])
    test = [data.test[i] for i in sorted(rng.choice(len(data.test), min(args.test_images, len(data.test)), replace=False))]
    test_x, test_y = encode(encoder, [(q, [b[1:] for b in bs]) for q, bs in test]), np.array([b[0] for _, bs in test for b in bs], int)
    print(f'{args.dataset}: {len(test)} test images, {len(test_y)} boxes', flush=True)
    held, returned = {}, []
    for t in range(data.nb_tasks):
        items, y = sample(data.task_images(t)[1], 40, rng)
        held[t] = encode(encoder, items), y
    out = dict(settings=vars(args), steps=[])
    for t in range(data.nb_tasks):
        items, y = sample(data.task_images(t)[0], args.per_class, rng)
        x = encode(encoder, items)
        if t:
            back = np.isin(y, data.seen(t - 1))
            if back.any():
                returned.append(novelty.scores(x[torch.from_numpy(back)]))
        novelty.write(x, y)
        seen, step = set(data.seen(t)), dict(task=t + 1, classes=len(data.seen(t)))
        past = novelty.scores(torch.cat([held[k][0] for k in range(t + 1)]))
        limits = dict(same={k: float(np.quantile(v, KEEP)) for k, v in past.items()})
        if returned:
            limits['returning'] = {k: float(np.quantile(np.concatenate([d[k] for d in returned]), KEEP)) for k in past}
        is_new = lambda labels: np.array([c not in seen for c in labels])
        if t + 1 < data.nb_tasks:
            step['next'] = compare(novelty.scores(held[t + 1][0]), is_new(held[t + 1][1]), limits)
        step['test'] = compare(novelty.scores(test_x), is_new(test_y), limits)
        weights = f'{run}/runs/task{t + 1}/weights/last.pt'
        if t + 1 in args.proposal_tasks and os.path.exists(weights):
            found = predict(YOLO(weights), test, settings, confidence=args.confidence)
            kind, hit = [], {'known': [], 'new': []}                   # of every proposal; of every object: was it found?
            for (_, bs), f in zip(test, found):
                g = np.array(bs, float).reshape(-1, 5)
                iou = box_iou(f[:, 1:5], g[:, 1:5]) if len(g) and len(f) else np.zeros((len(f), len(g)))
                for r in iou:
                    kind.append('background' if not len(r) or r.max() < .5 else 'known' if int(g[r.argmax(), 0]) in seen else 'new')
                for j, c in enumerate(g[:, 0]):
                    hit['known' if int(c) in seen else 'new'].append(bool(len(f)) and bool(iou[:, j].max() >= .5))
            kind, s = np.array(kind), novelty.scores(encode(encoder, [(q, f[:, 1:5]) for (q, _), f in zip(test, found)]))
            labelled = kind != 'background'
            step['proposals'] = dict(
                objects_found={k: round(100 * float(np.mean(v)), 1) if v else None for k, v in hit.items()},
                kinds={k: int((kind == k).sum()) for k in ('known', 'new', 'background')},
                known_against_new=compare({k: v[labelled] for k, v in s.items()}, kind[labelled] == 'new', limits),
                flagged={n: {k: {z: rate(v[kind == z], l[k]) for z in ('known', 'new', 'background')} for k, v in s.items()} for n, l in limits.items()})
        out['steps'].append(step)
        for w in ('next', 'test'):
            if step.get(w):
                print(f"task {t + 1} {w:4s} known {step[w]['n_known']:5d} new {step[w]['n_new']:5d} | " + ' | '.join(
                    f"{k} {v['auroc']} {v['same']} {v.get('returning')}" for k, v in step[w].items() if isinstance(v, dict)), flush=True)
        if 'proposals' in step:
            print(f"task {t + 1} proposals {json.dumps(step['proposals'])}", flush=True)
        os.makedirs(args.out, exist_ok=True)
        with open(f'{args.out}/{args.dataset}.json', 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
