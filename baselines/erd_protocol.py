"""ERD (Feng et al., CVPR 2022) on the task streams of this repository.

    ~/venvs/mmdet3/bin/python baselines/erd_protocol.py --dataset gc6d --split inc10 --device 0

Detector, losses and transforms come from an unmodified clone of github.com/Hi-FT/ERD (mmdetection 3.0.0). Kept from the release
(configs/gfl_increment): GFL with ResNet-50 and FPN; from the second task on, class and box responses of the previous model are
distilled at the anchors selected by mean + 2 standard deviations; SGD .01 for 16 images per step, momentum .9, weight decay 1e-4,
12 epochs, rate / 10 after epochs 8 and 11 (scaled with --epochs), flips. No image memory.

Differences
  - longer image side 640 (released 1333 x 800)
  - start: COCO-trained GFL with a new class layer (released: first phase trained from an ImageNet backbone)
  - the warm-up lasts 500 steps as released, but at most one epoch, since our tasks are short
  - here earlier classes return with labels, which the method does not foresee: its label loss covers only the classes after the first
    `ori_num_classes`. The class columns are therefore put in the order absent earlier, returning, new in every task: absent earlier
    classes are distilled, returning and new ones learn from the labels. --returning ignore gives the released behaviour: labels of
    returning classes are dropped, and a task without new classes is skipped
  - new class columns start at probability .01, the prior that the config asks for (released: from the second task on this initialization
    is skipped and they start near .5, which short tasks cannot undo)
  - the released loss sums the distillation over the images on a GPU, which are 2 there; with more images per GPU it is scaled by
    2 / --batch-size, so that its weight against the label losses is the released one
  - gradients are clipped at norm 35, the usual mmdetection value, against divergence with short warm-ups
"""
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

p = common.parser('erd', batch_size=16, epochs=12, first_epochs=12)
p.add_argument('--lr', type=float, default=.01, help='for 16 images per step, scaled with --batch-size')
p.add_argument('--returning', choices=['supervise', 'ignore'], default='supervise')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device

import numpy as np
import torch
from PIL import Image

CLONE = os.path.join(common.CLONES, 'ERD')
sys.path.insert(0, CLONE)
import mmdet
assert mmdet.__file__.startswith(CLONE), mmdet.__file__
from mmengine.config import Config, ConfigDict
from mmengine.dataset import Compose, pseudo_collate
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from mmdet.structures.bbox import HorizontalBoxes
init_default_scope('mmdet')
import mmdet.datasets.transforms, mmdet.models   # noqa: registers

COCO = os.path.expanduser('~/research/checkpoints/erd/gfl_r50_fpn_1x_coco_20200629_121244-25944287.pth')
CONFIG = os.path.join(CLONE, 'configs', 'gfl_increment', 'gfl_r50_fpn_1x_coco_first_40_%s.py')
CLS = ('bbox_head.gfl_cls.weight', 'bbox_head.gfl_cls.bias')


def config(n_classes, increment):
    c = Config.fromfile(CONFIG % ('incre_last_40_cats' if increment else 'cats')).model
    c.backbone.init_cfg = None            # weights are always loaded below
    c.bbox_head.num_classes = n_classes
    c.test_cfg.score_thr = .001           # as for YOLO26 (released .05)
    if increment:
        c.dist_loss_weight = 2 / args.batch_size
    return c


def prior(head, start):
    """class columns from `start` on as in the config: weights N(0, .01), probability .01"""
    with torch.no_grad():
        head.gfl_cls.weight[start:].normal_(0, .01)
        head.gfl_cls.bias[start:] = -float(np.log(99))


class Images(torch.utils.data.Dataset):
    def __init__(self, items, label, train):
        self.items, self.label = items, label
        self.pipeline = Compose([dict(type='LoadImageFromFile'), dict(type='Resize', scale=(args.image_size, args.image_size), keep_ratio=True)]
                                + ([dict(type='RandomFlip', prob=.5)] if train else [])
                                + [dict(type='PackDetInputs', meta_keys=('img_path', 'ori_shape', 'img_shape', 'scale_factor', 'flip', 'flip_direction')[:None if train else 4])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, boxes = self.items[i]
        with Image.open(path) as im:
            w, h = im.size
        boxes = [b for b in boxes if b[0] in self.label]
        b = (np.array([b[1:] for b in boxes], np.float32).reshape(-1, 4) * np.array([w, h, w, h], np.float32)).clip(0, [w, h, w, h]).astype(np.float32)
        return self.pipeline(dict(img_path=path, gt_bboxes=HorizontalBoxes(b), gt_bboxes_labels=np.array([self.label[b[0]] for b in boxes], np.int64),
                                  gt_ignore_flags=np.zeros(len(b), bool)))


def loader(items, label, train, size):
    return torch.utils.data.DataLoader(Images(items, label, train), size, shuffle=train, drop_last=train, collate_fn=pseudo_collate,
                                       num_workers=args.num_workers, pin_memory=True)


def main():
    out, data, order, rank = common.setup(args, 'erd')
    teacher_file, teacher_config = os.path.join(out, 'teacher.pth'), os.path.join(out, 'teacher.py')
    now = {}                              # model and column -> class index of the DataManager

    def fit(model, items, label, epochs):
        model.cuda().train()
        o = torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr=args.lr * args.batch_size / 16, momentum=.9, weight_decay=1e-4)
        steps = len(items) // args.batch_size
        warm, drops, done = min(500, steps), [round(epochs * 8 / 12), round(epochs * 11 / 12)], 0
        for epoch in range(epochs):
            start, sums = time.time(), {}
            for batch in loader(items, label, True, args.batch_size):
                for g in o.param_groups:
                    g['lr'] = args.lr * args.batch_size / 16 * .1 ** sum(epoch >= d for d in drops) * min(1, .001 + .999 * done / warm)
                batch = model.data_preprocessor(batch, True)
                total, parts = model.parse_losses(model.loss(batch['inputs'], batch['data_samples']))
                if not torch.isfinite(total):
                    raise RuntimeError(f'loss {total.item()} in epoch {epoch + 1}: { {k: float(v) for k, v in parts.items()} }')
                o.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 35)
                o.step()
                done += 1
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0) + v.detach()
            if float(sums.get('loss_dist_cls', 0)) / steps > 5:       # about .05 in a sound run
                raise RuntimeError(f"distillation diverged in epoch {epoch + 1}: {float(sums['loss_dist_cls']) / steps:.1f}")
            logging.info(f"  epoch {epoch + 1}/{epochs}: " + ', '.join(f'{k} {float(v) / steps:.3f}' for k, v in sums.items()) + f', {len(items) / (time.time() - start):.1f} images/s')

    def train(t, n_old, n_seen):
        items, new = data.task_images(t)[0], [int(c) for c in order[n_old:n_seen]]
        if not t:
            model = MODELS.build(config(n_seen, False))
            weights = torch.load(COCO, map_location='cpu')['state_dict']
            missing, unexpected = model.load_state_dict({k: v for k, v in weights.items() if k not in CLS}, strict=False)
            assert set(missing) == set(CLS) and all('integral' in k for k in unexpected), (missing, unexpected)
            prior(model.bbox_head, 0)
            fit(model, items, {c: i for i, c in enumerate(new)}, args.first_epochs)
            now.update(model=model.eval(), columns=new)
            return
        present = {b[0] for _, boxes in items for b in boxes}
        back = [c for c in now['columns'] if c in present] if args.returning == 'supervise' else []
        absent = [c for c in now['columns'] if c not in back]
        if not new and not back:
            logging.info('  nothing to learn from labels: task skipped')
            return
        if not absent:                    # the distillation needs a class: keep the one with the fewest boxes here
            count = {c: sum(b[0] == c for _, boxes in items for b in boxes) for c in back}
            absent = [min(back, key=count.get)]
            back.remove(absent[0])
        weights, earlier = {k: v.cpu() for k, v in now['model'].state_dict().items() if not k.startswith('ori_model.')}, absent + back
        pick = torch.tensor([now['columns'].index(c) for c in earlier])
        for k in CLS:
            weights[k] = weights[k][pick]
        torch.save(dict(state_dict=weights), teacher_file)
        Config(dict(model=config(len(earlier), False))).dump(teacher_config)
        c = config(len(earlier) + len(new), True)
        c.ori_setting = ConfigDict(ori_checkpoint_file=teacher_file, ori_num_classes=len(earlier), ori_config_file=teacher_config)
        now.clear()
        model = MODELS.build(c)
        model.ori_num_classes = len(absent)                             # the columns that are distilled; the others learn from labels
        assert torch.equal(model.bbox_head.gfl_cls.weight[:len(earlier)].cpu(), weights[CLS[0]]) and not any(q.requires_grad for q in model.ori_model.parameters())
        prior(model.bbox_head, len(earlier))
        logging.info(f'  {len(absent)} classes distilled, {len(back)} returning and {len(new)} new classes labelled')
        model.train = lambda mode=True, m=model: (type(m).train(m, mode), m.ori_model.eval())[0]
        fit(model, items, {c: i for i, c in enumerate(back + new)}, args.epochs)
        del model.train
        now.update(model=model.eval(), columns=earlier + new)

    @torch.no_grad()
    def predict(n_seen):
        found, model, columns = [], now['model'].cuda().eval(), np.array(now['columns'])
        for batch in loader([(path, []) for path, _ in data.test], {}, False, 2 * args.batch_size):
            for r in model.test_step(batch):
                h, w = r.ori_shape
                v = r.pred_instances
                found.append(np.c_[columns[v.labels.cpu().numpy()], (v.bboxes.cpu().numpy() / [w, h, w, h]).clip(0, 1), v.scores.cpu().numpy()])
        return found

    def state():
        return dict(model={k: v.cpu() for k, v in now['model'].state_dict().items() if not k.startswith('ori_model.')}, columns=now['columns'])

    def load(s, t):
        model = MODELS.build(config(len(s['columns']), False))
        model.load_state_dict(s['model'], strict=True)
        now.update(model=model.eval(), columns=s['columns'])
    common.run(args, out, data, train, predict, state, load)


if __name__ == '__main__':
    main()
