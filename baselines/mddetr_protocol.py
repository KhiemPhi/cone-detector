"""MD-DETR (Bhatt et al., ECCV 2024) on the task streams of this repository.

    python baselines/mddetr_protocol.py --dataset gc6d --split inc10 --device 0

The network and prompt memory are imported from an unmodified clone of github.com/GauravBh1010tt/MD-DETR; tasks and scores are
those of main_yolo.py (yolo/data.py, yolo/evaluation.py). Kept from the released code (engine.py, main.py, run.sh): COCO-pretrained
Deformable DETR, frozen backbone, encoder and decoder, 100 prompts of length 10, AdamW 1e-4 (class head, prompts) / 1e-5 (others),
32 images per step, gradient clipping .1, 11 epochs for the first task and 6 for the others, frozen class weights of earlier
classes, pseudo-labels from the pass without prompts (score > .65, top 5).

Differences
  - longer image side 640 as for YOLO26 (released: 800 x 1333)
  - classes are renumbered in order of arrival, because the code assumes that each task adds the next block of class indices
  - here earlier classes return with labels: pseudo-labels that overlap a given box (IoU >= .5) are dropped, as in yolo/learners.py
  - pseudo-labels are limited to index < number of earlier classes (released: <=, which lets in the first new class)
  - the class bias starts at the prior probability .01, as the model code intends (released: loading the pretrained weights resets it
    to 0, so every class starts at probability .5, which our short tasks cannot undo)
  - optional, --base-lr: encoder and decoder are trained in the first task and frozen afterwards (released: always frozen, COCO weights)
  - the query loss is left out: the released code computes it under no_grad, so it has no effect on training
"""
import argparse
import json
import logging
import math
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True, choices=['core50', 'gc6d', 'instrument28', 'lab', 'master'])
p.add_argument('--split', default='inc10')
p.add_argument('--device', default='0')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--repo', default=os.path.expanduser('~/research/repos/baselines/MD-DETR'))
p.add_argument('--image-size', type=int, default=640)
p.add_argument('--batch-size', type=int, default=4)
p.add_argument('--first-epochs', type=int, default=11)
p.add_argument('--epochs', type=int, default=6)
p.add_argument('--num-workers', type=int, default=6)
p.add_argument('--prefix', default='mddetr')
p.add_argument('--step-images', type=int, default=32, help='images per optimizer step')
p.add_argument('--lr', type=float, default=1e-4, help='class head and prompts')
p.add_argument('--lr-old', type=float, default=1e-5, help='other trainable weights')
p.add_argument('--base-lr', type=float, help='train encoder and decoder too in the first task, everything but the backbone at this rate')
p.add_argument('--held-out', action='store_true', help='score on the held-out training images of the trained tasks, not on the test images')
p.add_argument('--score-every', type=int, help='also score every n epochs')
p.add_argument('--memory-gb', type=float, help='limit of GPU memory, to share a GPU')
p.add_argument('--max-tasks', type=int)
p.add_argument('--max-train', type=int)
p.add_argument('--max-test', type=int)
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device   # before torch is imported

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from yolo.data import DataManager
from yolo.evaluation import box_iou
from yolo.protocol_scores import learned, step_scores
sys.path.insert(0, args.repo)
from models.configuration_deformable_detr import DeformableDetrConfig
import models.modeling_deformable_detr as network
from models.modeling_deformable_detr import DeformableDetrForObjectDetection
sys.path.append(os.path.join(os.path.dirname(args.repo), '_build', 'lib'))
try:
    import MultiScaleDeformableAttention   # compiled attention operator; without it the clone falls back to slower PyTorch code
    network.MultiScaleDeformableAttention = MultiScaleDeformableAttention
except ImportError:
    print('compiled attention operator not found: slow version')

PRETRAINED, WEIGHT_DECAY, CLIP = 'SenseTime/deformable-detr', 1e-4, .1
PSEUDO_SCORE, PSEUDO_TOP = .65, 5
MEAN, STD = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]


class Images(torch.utils.data.Dataset):
    def __init__(self, items, rank):
        self.items, self.rank = items, rank

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        r = args.image_size / max(im.size)
        im = im.resize((round(im.width * r), round(im.height * r)), Image.BILINEAR)
        x = (torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255 - MEAN) / STD
        b = torch.tensor([b[1:] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        return x, dict(class_labels=torch.tensor([self.rank[b[0]] for b in boxes], dtype=torch.int64),
                       boxes=torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1))


def collate(batch):
    h, w = (max(x.shape[k] for x, _ in batch) for k in (1, 2))
    images, mask = torch.zeros(len(batch), 3, h, w), torch.zeros(len(batch), h, w, dtype=torch.long)
    for i, (x, _) in enumerate(batch):
        images[i, :, :x.shape[1], :x.shape[2]] = x
        mask[i, :x.shape[1], :x.shape[2]] = 1
    return images, mask, [t for _, t in batch]


def loader(items, rank, size, shuffle):
    return torch.utils.data.DataLoader(Images(items, rank), size, shuffle=shuffle, collate_fn=collate, num_workers=args.num_workers, pin_memory=True)


def corners(b):
    return np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


def top(outputs, n):
    """the n best (score, class, box) of every image"""
    prob = outputs.logits.sigmoid()
    s, i = prob.flatten(1).topk(n, 1)
    return s, i % prob.shape[2], outputs.pred_boxes.gather(1, (i // prob.shape[2])[..., None].expand(-1, -1, 4))


def add_pseudo_labels(targets, outputs, n_old):
    added = 0
    for t, s, c, b in zip(targets, *top(outputs, PSEUDO_TOP)):
        keep = (s >= PSEUDO_SCORE) & (c < n_old)
        if keep.any() and len(t['boxes']):
            overlap = box_iou(corners(b.cpu().numpy()), corners(t['boxes'].cpu().numpy())).max(1)
            keep &= torch.from_numpy(overlap < .5).to(keep.device)
        t['class_labels'], t['boxes'] = torch.cat([t['class_labels'], c[keep]]), torch.cat([t['boxes'], b[keep]])
        added += int(keep.sum())
    return added


def train(model, items, rank, n_old, epochs, evaluate):
    named, base = [(n, q) for n, q in model.named_parameters()], args.base_lr and not n_old
    for n, q in named:
        q.requires_grad = not ({'backbone'} if base else {'backbone', 'encoder', 'decoder'}) & set(n.split('.'))
    new = [q for n, q in named if q.requires_grad and ('class_embed' in n or 'prompts' in n)]
    old = [q for n, q in named if q.requires_grad and not ('class_embed' in n or 'prompts' in n)]
    optimizer = torch.optim.AdamW([dict(params=new, lr=args.base_lr if base else args.lr), dict(params=old, lr=args.base_lr if base else args.lr_old)], weight_decay=WEIGHT_DECAY)
    logging.info(f"  trainable: {sum(q.numel() for q in new + old) / 1e6:.1f} of {sum(q.numel() for _, q in named) / 1e6:.1f} M weights")
    head, accumulate = model.class_embed[0], args.step_images // args.batch_size   # one head shared by the decoder layers
    model.train()
    for epoch in range(epochs):
        start, total, pseudo, batches = time.time(), 0., 0, loader(items, rank, args.batch_size, True)
        for k, (x, mask, targets) in enumerate(batches, 1):
            x, mask = x.cuda(non_blocking=True), mask.cuda(non_blocking=True)
            targets = [{n: v.cuda() for n, v in t.items()} for t in targets]
            with torch.no_grad():
                plain = model(pixel_values=x, pixel_mask=mask, train=False)
            if n_old:
                pseudo += add_pseudo_labels(targets, plain, n_old)
            loss = model(pixel_values=x, pixel_mask=mask, labels=targets, query=plain.last_hidden_state, train=True).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'loss {loss.item()} in epoch {epoch + 1}, batch {k}')
            (loss / accumulate).backward()
            total += loss.item()
            if k % accumulate == 0 or k == len(batches):
                head.weight.grad[:n_old] = 0
                head.bias.grad[:n_old] = 0
                torch.nn.utils.clip_grad_norm_(new + old, CLIP)
                optimizer.step()
                optimizer.zero_grad()
        logging.info(f'  epoch {epoch + 1}/{epochs}: loss {total / len(batches):.3f}, {pseudo} pseudo-labels, '
                     f'{len(items) / (time.time() - start):.1f} images/s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
        if args.score_every and (epoch + 1) % args.score_every == 0 and epoch + 1 < epochs:
            v = evaluate()
            logging.info(f"  epoch {epoch + 1}: mAP50 {v['mAP50']:.2f}, by task {v['mAP50_by_task']}")
            model.train()


@torch.no_grad()
def predict(model, items, rank, order, n_seen):
    """as yolo/detector.py: 100 detections per image, [class, x1, y1, x2, y2 (relative), score]"""
    model.eval()
    out = []
    for x, mask, _ in loader([(path, []) for path, _ in items], rank, 2 * args.batch_size, False):
        x, mask = x.cuda(non_blocking=True), mask.cuda(non_blocking=True)
        plain = model(pixel_values=x, pixel_mask=mask, train=False)
        found = model(pixel_values=x, pixel_mask=mask, query=plain.last_hidden_state, train=False)
        found.logits = found.logits[:, :, :n_seen]
        for s, c, b in zip(*(v.cpu().numpy() for v in top(found, 100))):
            out.append(np.c_[order[c], corners(b).clip(0, 1), s])
    return out


def main():
    log_dir = os.path.join(ROOT, 'logs', 'baselines', args.dataset, args.split, args.prefix, f'seed{args.seed}')
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s => %(message)s', force=True,
                        handlers=[logging.FileHandler(os.path.join(log_dir, 'train.log')), logging.StreamHandler(sys.stdout)])
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    settings = dict(vars(args), method='mddetr', init=PRETRAINED, data_path=os.path.join(ROOT, 'data', 'yolo_protocols', f'{args.dataset}_{args.split}'))
    data = DataManager(settings)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(args.memory_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    if args.held_out:
        data.test = sum((data.task_images(t)[1] for t in range(args.max_tasks or data.nb_tasks)), [])[:args.max_test]
        data.ground_truth = [np.array(boxes, float).reshape(-1, 5) for _, boxes in data.test]
    order = np.array(sum(data.tasks, []))                  # new index -> class index of the DataManager
    rank = {int(c): i for i, c in enumerate(order)}
    assert len(order) == len(data.classes)
    config = DeformableDetrConfig()
    config.num_labels = len(order) + 1                     # last one: background, as released
    config.PREV_INTRODUCED_CLS, config.CUR_INTRODUCED_CLS = 0, len(data.tasks[0])
    config.use_prompts, config.n_tasks, config.num_prompts, config.prompt_len, config.local_query = 1, data.nb_tasks, 100, 10, 1
    assert config.num_prompts >= data.nb_tasks, 'every task needs a prompt'
    model = DeformableDetrForObjectDetection.from_pretrained(PRETRAINED, config=config, ignore_mismatched_sizes=True, default=False).cuda()
    torch.nn.init.constant_(model.class_embed[0].bias, -math.log(99))   # see the docstring
    logging.info(f'{settings}\nimages {data.n_images}, {len(data.classes)} classes, {data.nb_tasks} tasks')
    out, file = dict(settings=settings, classes=data.classes, tasks=data.tasks, images=data.n_images, steps=[]), os.path.join(log_dir, 'results.json')
    checkpoint = os.path.join(log_dir, 'last.pt')
    if os.path.exists(checkpoint):                         # written after every completed task
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert {**{k: p.get_default(k) for k in vars(args)}, **saved['settings']} == settings, 'settings differ from those of the checkpoint'
        model.load_state_dict(saved['model'])
        out['steps'] = saved['steps']
        logging.info(f"resumed after task {len(out['steps'])}")
    for t in range(len(out['steps']), min(data.nb_tasks, args.max_tasks or data.nb_tasks)):
        start, n_old, n_seen = time.time(), len(data.seen(t - 1)) if t else 0, len(data.seen(t))
        torch.manual_seed(args.seed + t)
        model.model.prompts.set_task_id(t)
        model.invalid_cls_logits = list(range(n_seen, config.num_labels))
        logging.info(f'task {t + 1}: {n_old} earlier and {n_seen - n_old} new classes')
        evaluate = lambda: step_scores(predict(model, data.test, rank, order, n_seen), data, t)
        train(model, data.task_images(t)[0], rank, n_old, args.epochs if t else args.first_epochs, evaluate)
        step = dict(detector=evaluate())
        if not args.held_out:
            step['learned'] = learned(data, t, lambda: predict(model, data.test, rank, order, n_seen))
            logging.info(f"  current task, held-out images: {step['learned']}")
        step['minutes'] = round((time.time() - start) / 60, 1)
        out['steps'].append(step)
        logging.info(f"task {t + 1}: detector {step['detector']['mAP50']:.2f}, by task {step['detector']['mAP50_by_task']} ({step['minutes']} min)")
        torch.save(dict(model=model.state_dict(), steps=out['steps'], settings=settings), checkpoint + '.tmp')
        os.replace(checkpoint + '.tmp', checkpoint)
        with open(file, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
