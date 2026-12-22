"""CL-DETR (Liu et al., CVPR 2023) on the task streams of this repository.

    ~/venvs/mddetr/bin/python baselines/cldetr_protocol.py --dataset gc6d --split inc10 --device 0

Network, losses and both training loops (engine.py) are imported from an unmodified clone of github.com/yaoyao-liu/CL-DETR. Kept from
the release: the 10 best predictions of the previous model are added to the labels unless they overlap a given box (IoU >= .7), all
weights are trained, AdamW 2e-4 (backbone, sampling offsets, reference points 2e-5) with 8 images per step (released: 4 GPUs x 2),
rate / 10 after 80 % of the epochs, gradient clipping .1; then 20 epochs on an image memory of 10 % of every task so far.
THE METHOD STORES IMAGES: compare it with that in mind.

Two points where the released code, which is followed here, is not what the paper or the code at first sight says
  - the distillation loss is computed but its addition to the total loss is commented out: the previous model acts by its labels only
  - both optimizers share their parameter groups, so the memory phase starts at the already lowered rate (2e-5), then 2e-6 after 10 epochs

Differences
  - longer image side 640 (released 1333); the scales of the augmentation are reduced by the same factor, .6 for 4:3 images
  - start: COCO-trained Deformable DETR with a new class head, for all tasks' classes (released: first phase trained on COCO itself)
  - fewer epochs (released: 50 per phase), see --epochs
  - an image has the labels of all its known objects, also of returning classes
"""
import contextlib
import copy
import logging
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

p = common.parser('cldetr', batch_size=8, epochs=12, first_epochs=12)
p.add_argument('--memory-rate', type=float, default=.1)
p.add_argument('--memory-epochs', type=int, default=20)
p.add_argument('--check', action='store_true', help='compare the converted COCO weights with the original model and stop')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device

import numpy as np
import torch
import torchvision
from PIL import Image

CLONE = os.path.join(common.CLONES, 'CL-DETR')
sys.path[:0] = [CLONE, os.path.join(common.CLONES, '_build', 'lib')]   # _build/lib: the compiled attention operator
version, torchvision.__version__ = torchvision.__version__, '0.9'      # the clone reads '0.23' as 0.2
import datasets.transforms as T
import util.misc as utils
from engine import train_one_epoch, train_one_epoch_incremental
from main import get_args_parser
from models import build_model
torchvision.__version__ = version

PRETRAINED = 'SenseTime/deformable-detr'


def coco_weights():
    """(weights under the names of the clone, transformers model)"""
    from transformers import DeformableDetrForObjectDetection
    hf = DeformableDetrForObjectDetection.from_pretrained(PRETRAINED)
    old, new = hf.state_dict(), {}
    for k, v in old.items():
        if k.startswith('model.') and k.split('.')[1] in ('class_embed', 'bbox_embed') or 'self_attn.k_proj' in k or 'self_attn.v_proj' in k and 'decoder' in k:
            continue
        decoder = '.decoder.' in k
        for a, b in (('model.backbone.conv_encoder.model.', 'backbone.0.body.'), ('model.query_position_embeddings', 'query_embed'),
                     ('model.input_proj', 'input_proj'), ('model.', 'transformer.')):
            if k.startswith(a):
                k = b + k[len(a):]
                break
        for a, b in (('encoder_attn_layer_norm', 'norm1'), ('self_attn_layer_norm', 'norm2' if decoder else 'norm1'),
                     ('final_layer_norm', 'norm3' if decoder else 'norm2'), ('encoder_attn', 'cross_attn'), ('.fc1', '.linear1'), ('.fc2', '.linear2')):
            k = k.replace(a, b)
        if decoder and 'self_attn.q_proj' in k:
            source = next(s for s, w in old.items() if w is v or w.data_ptr() == v.data_ptr())
            v = torch.cat([old[source.replace('q_proj', q)] for q in ('q_proj', 'k_proj', 'v_proj')])
            k = k.replace('q_proj.', 'in_proj_')
        new[k] = v
    return new, hf


def build(n_classes):
    a = get_args_parser().parse_args(['--num_workers', '0'])
    model, criterion, post = build_model(a)                             # 91 COCO classes
    weights, hf = coco_weights()
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if 'num_batches' not in k]
    unexpected = [k for k in unexpected if 'num_batches' not in k]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    if args.check:
        model, hf = model.cuda().eval(), hf.cuda().eval()
        x = torch.randn(2, 3, 480, 640).cuda()
        with torch.no_grad():
            ours, theirs = model(utils.NestedTensor(x, torch.zeros(2, 480, 640, dtype=torch.bool).cuda())), hf(pixel_values=x)
        print('largest difference: logits', float((ours['pred_logits'] - theirs.logits).abs().max()), 'of', float(theirs.logits.abs().max()),
              'boxes', float((ours['pred_boxes'] - theirs.pred_boxes).abs().max()))
        sys.exit()
    head = torch.nn.Linear(model.class_embed[0].in_features, n_classes)
    torch.nn.init.constant_(head.bias, -math.log(99))                   # as in the clone
    model.class_embed = torch.nn.ModuleList([head] * len(model.class_embed))
    criterion.num_classes = n_classes
    return a, model.cuda(), criterion, post


def transforms(train):
    s = args.image_size / 1333 * (1333 / 1067)                          # 4:3 images: 800 x 1067 -> 480 x 640
    r = lambda sizes: [round(v * s) for v in sizes]
    scales, normalize = r(range(480, 801, 32)), T.Compose([T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
    if not train:
        return T.Compose([T.RandomResize([scales[-1]], max_size=args.image_size), normalize])
    return T.Compose([T.RandomHorizontalFlip(), T.RandomSelect(
        T.RandomResize(scales, max_size=args.image_size),
        T.Compose([T.RandomResize(r([400, 500, 600])), T.RandomSizeCrop(*r([384, 600])), T.RandomResize(scales, max_size=args.image_size)])), normalize])


class Images(torch.utils.data.Dataset):
    def __init__(self, items, rank, train):
        self.items, self.rank, self.transforms = items, rank, transforms(train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        w, h = im.size
        if max(w, h) > 2 * args.image_size:   # large instrument images: one quick reduction first
            f = 2 * args.image_size / max(w, h)
            im = im.resize((round(w * f), round(h * f)), Image.BILINEAR)
            w, h = im.size
        b = (torch.tensor([b[1:] for b in boxes], dtype=torch.float32).reshape(-1, 4) * torch.tensor([w, h, w, h])).clamp(min=0)
        b[:, 0::2].clamp_(max=w)
        b[:, 1::2].clamp_(max=h)
        size = torch.tensor([h, w])
        return self.transforms(im, dict(boxes=b, labels=torch.tensor([self.rank[b[0]] for b in boxes], dtype=torch.int64), image_id=torch.tensor([i]),
                                        area=(b[:, 2:] - b[:, :2]).prod(1), iscrowd=torch.zeros(len(b), dtype=torch.int64), orig_size=size, size=size))


def loader(items, rank, train, size):
    return torch.utils.data.DataLoader(Images(items, rank, train), size, shuffle=train, drop_last=train, collate_fn=utils.collate_fn,
                                       num_workers=args.num_workers, pin_memory=True)


def main():
    out, data, order, rank = common.setup(args, 'cldetr')
    a, model, criterion, post = build(len(order))
    memory = []
    details = open(os.path.join(out, 'engine.log'), 'a')

    def optimizer(lr, drop):
        group = lambda n: 1 if any(k in n for k in a.lr_backbone_names) else 2 if any(k in n for k in a.lr_linear_proj_names) else 0
        groups = [dict(params=[q for n, q in model.named_parameters() if q.requires_grad and group(n) == g], lr=lr * f) for g, f in enumerate((1, .1, .1))]
        o = torch.optim.AdamW(groups, lr=lr, weight_decay=a.weight_decay)
        return o, torch.optim.lr_scheduler.StepLR(o, drop)

    def epochs(name, items, n, lr, drop, old=None):
        o, schedule = optimizer(lr, drop)
        for epoch in range(n):
            start, batches = time.time(), loader(items, rank, True, args.batch_size)
            with contextlib.redirect_stdout(details):
                stats = (train_one_epoch_incremental(model, old, a.ref_loss_overall_coef, criterion, post, batches, o, torch.device('cuda'), epoch, a.clip_max_norm)
                         if old else train_one_epoch(model, criterion, batches, o, torch.device('cuda'), epoch, a.clip_max_norm))
            schedule.step()
            details.flush()
            logging.info(f"  {name} {epoch + 1}/{n}: loss {stats['loss']:.3f}, class {stats['loss_ce']:.3f}, {len(items) / (time.time() - start):.1f} images/s")

    def train(t, n_old, n_seen):
        items, old = data.task_images(t)[0], None
        if t:
            old = copy.deepcopy(model).eval().requires_grad_(False)
        n = args.epochs if t else args.first_epochs
        epochs('epoch', items, n, a.lr, max(1, round(.8 * n)), old)
        keep = np.random.default_rng([args.seed, t]).permutation(len(items))[:round(args.memory_rate * len(items))]
        memory.append([items[i] for i in sorted(keep)])
        if t and args.memory_epochs:
            epochs('memory epoch', sum(memory, []), args.memory_epochs, a.lr / 10, max(1, args.memory_epochs // 2))

    @torch.no_grad()
    def predict(n_seen):
        model.eval()
        found = []
        for samples, targets in loader([(path, []) for path, _ in data.test], rank, False, 2 * args.batch_size):
            o = model(samples.to('cuda'))
            o['pred_logits'] = o['pred_logits'][:, :, :n_seen]
            for r in post['bbox'](o, torch.ones(len(targets), 2).cuda(), 100):
                found.append(np.c_[order[r['labels'].cpu().numpy()], r['boxes'].cpu().numpy().clip(0, 1), r['scores'].cpu().numpy()])
        return found

    def load(s, t):
        model.load_state_dict(s['model'])
        memory[:] = [[(path, [tuple(b) for b in boxes]) for path, boxes in m] for m in s['memory']]
    common.run(args, out, data, train, predict, lambda: dict(model=model.state_dict(), memory=memory), load)


if __name__ == '__main__':
    main()
