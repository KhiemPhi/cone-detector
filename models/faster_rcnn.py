"""Faster R-CNN with a ResNet-50 FPN backbone (torchvision), initialised from ImageNet classification weights."""
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn

from utils.toolkit import DEVICE, amp

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def build(args, n_classes, compiled=True):
    """n_classes + background outputs from the start; classes of later tasks are simply not trained yet"""
    m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1, num_classes=n_classes + 1,
                                trainable_backbone_layers=3, min_size=tuple(args['train_sizes']), max_size=args['train_max_size'])
    m = m.to(DEVICE)
    if compiled:   # off when forward hooks inside the ResNet are needed
        m = m.to(memory_format=torch.channels_last)
        m.backbone.body.forward = torch.compile(m.backbone.body.forward)
    return m


def test_size(m, args):
    m.transform.min_size, m.transform.max_size = (args['test_size'],), args['test_max_size']


def read(path):
    with Image.open(path) as im:
        return TF.to_tensor(im.convert('RGB')).to(DEVICE)


def protected_layers(m):
    """name -> layer, for the layers whose updates are projected: trainable backbone / FPN convolutions and the box head"""
    out = {k: v for k, v in m.backbone.named_modules() if isinstance(v, torch.nn.Conv2d) and v.weight.requires_grad}
    out['box_head.fc6'], out['box_head.fc7'] = m.roi_heads.box_head.fc6, m.roi_heads.box_head.fc7
    return out


@torch.no_grad()
def predict(m, paths, args):
    """one test pass -> per image (n, 6) [class, x1, y1, x2, y2 (relative), score], at most 100 detections"""
    m.eval()
    test_size(m, args)
    m.roi_heads.score_thresh, m.roi_heads.detections_per_img = .001, 100
    out = []
    for k in range(0, len(paths), 8):
        xs = [read(p) for p in paths[k:k + 8]]
        with amp(args['test_amp']):
            results = m(xs)
        for x, r in zip(xs, results):
            h, w = x.shape[-2:]
            b = r['boxes'].float().cpu().numpy() / [w, h, w, h]
            out.append(np.c_[r['labels'].cpu().numpy() - 1, b, r['scores'].float().cpu().numpy()].reshape(-1, 6))
    return out


@torch.no_grad()
def labelled_box_features(m, items):
    """fc7 features (n, 1024) of the labelled boxes of the images, and their classes"""
    m.eval()
    feats, classes = [], []
    for k in range(0, len(items), 8):
        xs, targets = [], []
        for path, boxes in items[k:k + 8]:
            x = read(path)
            h, w = x.shape[-2:]
            b = torch.tensor([[x1 * w, y1 * h, x2 * w, y2 * h] for _, x1, y1, x2, y2 in boxes], dtype=torch.float32, device=DEVICE).reshape(-1, 4)
            xs.append(x)
            targets.append(dict(boxes=b))
            classes += [int(c) for c, *_ in boxes]
        with amp():
            il, targets = m.transform(xs, targets)
            fc7 = m.roi_heads.box_head(m.roi_heads.box_roi_pool(m.backbone(il.tensors), [t['boxes'] for t in targets], il.image_sizes))
        feats.append(fc7.float().cpu())
    return torch.cat(feats), torch.tensor(classes)


@torch.no_grad()
def proposals(m, paths, n):
    """yields per image: the top-n RPN proposals (relative), fc7 features, class probabilities and class-wise regressed boxes (relative)"""
    m.eval()
    for k in range(0, len(paths), 8):
        xs = [read(p) for p in paths[k:k + 8]]
        with amp():
            il, _ = m.transform(xs)
            fm = m.backbone(il.tensors)
            boxes = [p[:n].float() for p in m.rpn(il, fm)[0]]
            fc7 = m.roi_heads.box_head(m.roi_heads.box_roi_pool(fm, boxes, il.image_sizes))
            logits, deltas = m.roi_heads.box_predictor(fc7)
        count = [len(b) for b in boxes]
        regressed = m.roi_heads.box_coder.decode(deltas.float(), boxes).split(count)
        prob = torch.softmax(logits.float(), 1).split(count)
        for b, f, p, r, (h, w) in zip(boxes, fc7.float().split(count), prob, regressed, il.image_sizes):
            size = torch.tensor([w, h, w, h], device=DEVICE).float()
            yield (b / size).cpu(), f.cpu(), p.cpu(), (torchvision.ops.clip_boxes_to_image(r, (h, w)) / size).half().float().cpu()
