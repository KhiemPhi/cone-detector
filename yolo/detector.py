"""YOLO26 through ultralytics: training, prediction, and neck features at given boxes."""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from ultralytics import YOLO

from utils.toolkit import DEVICE

STRIDES = (8, 16, 32)


def train_detector(args, data, init, log_dir, name, trainer=None):
    """init: detector checkpoint, or classification weights '<model>-cls.pt' (backbone only, new neck and head)"""
    extra = dict(trainer=trainer) if trainer else {}
    if init.endswith('-cls.pt'):
        model = YOLO(os.path.basename(init).replace('-cls.pt', '.yaml'))
        extra['pretrained'] = init
    else:
        model = YOLO(init)
    project = os.path.abspath(os.path.join(log_dir, 'runs'))
    model.train(data=data, epochs=args['epochs'], imgsz=args['image_size'], batch=args['batch_size'], seed=args['current_seed'], device=0,
                project=project, name=name, exist_ok=True, verbose=False, plots=False, workers=args['num_workers'], val=False,
                fliplr=.5, mosaic=1., close_mosaic=2, **extra)
    return os.path.join(project, name, 'weights', 'last.pt')


def predict(model, items, args, classes=None, confidence=.001):
    """one (n, 6) array per image: [class, x1, y1, x2, y2 (relative), score], restricted to `classes`"""
    out = []
    for k in range(0, len(items), 32):
        for r in model.predict([p for p, _ in items[k:k + 32]], conf=confidence, imgsz=args['image_size'], verbose=False, max_det=100):
            b = r.boxes
            p = torch.cat([b.cls[:, None], b.xyxyn, b.conf[:, None]], 1).cpu().numpy().reshape(-1, 6)
            out.append(p if classes is None else p[np.isin(p[:, 0], classes)])
    return out


def letterbox(path, size):
    """the geometry of ultralytics' predictor: longer side to `size`, centred padding to a multiple of 32"""
    with Image.open(path) as im:
        im = im.convert('RGB')
    r = min(size / im.width, size / im.height)
    w, h = round(im.width * r), round(im.height * r)
    pw, ph = -w % 32, -h % 32
    x = torch.from_numpy(np.array(im.resize((w, h), Image.BILINEAR))).permute(2, 0, 1).float() / 255
    return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=114 / 255), (w, h, pw // 2, ph // 2)


def to_xyxy(b):
    return torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


def roi_features(maps, boxes):
    """maps: P3, P4, P5 of one image; boxes (n, 4) in input pixels -> (n, 448), spatial mean of a 7 x 7 RoIAlign per level"""
    return torch.cat([torchvision.ops.roi_align(m.float(), [boxes], 7, 1 / s, 2, True).mean((2, 3)) for m, s in zip(maps, STRIDES)], 1)


class Neck:
    """neck features of a detector; a context manager, so that the hook is removed"""

    def __init__(self, model, size):
        self.net, self.size = model.model.to(DEVICE).eval(), size
        self.head = self.net.model[-1]

    def __enter__(self):
        self.hook = self.head.register_forward_pre_hook(lambda _, a: setattr(self, 'maps', a[0]))
        return self

    def __exit__(self, *_):
        self.hook.remove()

    @torch.no_grad()
    def __call__(self, path, boxes, proposals=0):
        """features of the relative boxes, followed by those of the top `proposals` detections; also returns all boxes (relative)"""
        x, (w, h, px, py) = letterbox(path, self.size)
        scale, shift = torch.tensor([w, h, w, h], device=DEVICE), torch.tensor([px, py, px, py], device=DEVICE)
        y = self.net(x[None].to(DEVICE))
        b = torch.as_tensor(np.asarray(boxes, np.float32), device=DEVICE).reshape(-1, 4)
        if proposals:
            b = torch.cat([b, ((self._top(y, proposals) - shift) / scale).clamp(0, 1)])
        return roi_features(self.maps, b * scale + shift), b

    def _top(self, y, n):
        y = y[0] if isinstance(y, (tuple, list)) else y
        if y.shape[1] > y.shape[2]:
            y = y.transpose(1, 2)
        s = y[0, 4:].max(0)[0]
        top = s.topk(min(4 * n, len(s)))[1]
        b = y[0, :4, top].T
        b = b if self.head.end2end else to_xyxy(b)
        return b[torchvision.ops.nms(b.float(), s[top].float(), .5)[:n]]
