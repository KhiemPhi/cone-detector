"""The cone head: where YOLO's class branch gives class scores, this one gives a feature, and the cones live on that feature.

Shape    one branch per output level, as the class branch of YOLO26 (two depthwise-separable blocks), ending in DIM numbers per point.
Reading  a box is read at the points that predict it (the best BEST by score x IoU ** POWER among those whose box overlaps it by half),
         not averaged over its area: an average mixes in the neighbours that lie in the same box.
The branch is part of the detector (detector.model[-1].cone): trained, averaged and saved with it. It is not frozen; the cones follow it by
the map old -> new, as they do for box features."""
import torch
import torch.nn as nn
import torchvision
from ultralytics.nn.modules.conv import Conv, DWConv

DIM, BEST, POWER = 128, 5, 6


class ConeHead(nn.Module):
    def __init__(self, channels, dim=DIM, both=False):
        super().__init__()
        self.dim, self.both = dim, both                           # both: a cone feature is this head's, followed by the box average of the backbone
        self.levels = nn.ModuleList(nn.Sequential(DWConv(c, c, 3), Conv(c, dim, 1), DWConv(dim, dim, 3), Conv(dim, dim, 1), nn.Conv2d(dim, dim, 1)) for c in channels)

    def forward(self, maps):
        """neck maps -> (images, points, dim), points in the order of the detector's predictions"""
        return torch.cat([level(m).flatten(2) for level, m in zip(self.levels, maps)], 2).transpose(1, 2).float()


def attach(detector, both=False):
    head = detector.model[-1]
    if getattr(head, 'cone', None) is None:
        head.cone = ConeHead([branch[0][0].conv.in_channels for branch in head.cv3], both=both).to(next(detector.parameters()).device)
    return detector


def has_head(net):
    return getattr(net.model[-1], 'cone', None) is not None


def reads_both(net):
    return has_head(net) and getattr(net.model[-1].cone, 'both', False)


class Tap:
    """keeps what the detection head saw and predicted in the last pass of `net`"""

    def __init__(self, net):
        self.head = net.model[-1]
        self.hook = self.head.register_forward_hook(self.keep)

    def keep(self, _, args, out):
        self.maps, self.out = list(args[0]), out

    def features(self):
        """(images, points, dim), in full precision"""
        with torch.autocast('cuda', enabled=False):
            return self.head.cone([m.float() for m in self.maps])

    @torch.no_grad()
    def predictions(self):
        """boxes (images, points, 4) x1 y1 x2 y2 in pixels, objectness (images, points)"""
        p = self.out[1] if isinstance(self.out, tuple) else self.out
        p = p.get('one2many', p)
        b = self.head._get_decode_boxes(dict(p, boxes=p['boxes'].float())).transpose(1, 2)
        return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], 2), p['scores'].float().sigmoid().amax(1)

    def close(self):
        self.hook.remove()


@torch.no_grad()
def points_of(boxes, predicted, score, count=BEST):
    """rois (n, 5: image, x1 y1 x2 y2 in pixels) -> the points that predict each of them (n, count) and their weights;
    a box nobody predicts is read at the points whose boxes come nearest"""
    at, weight = torch.zeros(len(boxes), count, dtype=torch.long, device=boxes.device), torch.zeros(len(boxes), count, device=boxes.device)
    for i in boxes[:, 0].unique().long().tolist():
        k = (boxes[:, 0] == i).nonzero()[:, 0]
        iou = torchvision.ops.box_iou(boxes[k, 1:].float(), predicted[i])
        good = score[i][None] * iou ** POWER
        top = torch.where(iou >= .5, 1 + good, iou).topk(count, 1).indices
        w = torch.where(iou.gather(1, top) >= .5, good.gather(1, top), torch.zeros_like(top, dtype=good.dtype))
        w[:, 0] = w[:, 0].clamp(min=1e-6)
        at[k], weight[k] = top, w / w.sum(1, keepdim=True)
    return at, weight


def read(features, boxes, at, weight):
    """(images, points, dim) -> (n, dim)"""
    return (features[boxes[:, 0].long()[:, None], at] * weight[..., None]).sum(1)


def read_boxes(tap, boxes):
    """rois -> their features, from the last pass of the tapped network"""
    return read(tap.features(), boxes, *points_of(boxes, *tap.predictions()))
