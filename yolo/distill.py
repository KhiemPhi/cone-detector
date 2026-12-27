"""The student side of the teacher experiment: a small head on the detector's box feature that gives the feature a frozen
teacher has for the box's crop, with the rest of the frame (hands, background) as context through one attention block.

Head        box feature -> query; the cells of the last backbone map, each with what it is (hand, instrument, background:
            predicted by a 1 x 1 layer of the same map) and where it lies relative to the box -> keys; one cross-attention
            block; [box feature, attended context] -> the teacher's space.
Memory      the cones of the classes live in the teacher's space and are written from the teacher's features; they never move.
BayesMemory along a stream the label of a frame is a belief that the frames before carry on; one frame's evidence is weak,
            the belief changes when the evidence adds up, and faster when the picture itself changes.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

LAYERS = (4, 6, 8)
BACKGROUND, HAND, TOOL, UNSURE = 0, 1, 2, -100


class Head(torch.nn.Module):
    def __init__(self, dims, out, context=True, width=128):
        super().__init__()
        D = 2 * sum(dims)
        self.context, self.scale = context, torch.nn.LayerNorm(D)
        if context:
            self.query, self.cells, self.kind = torch.nn.Linear(D, width), torch.nn.Conv2d(dims[-1], width, 1), torch.nn.Conv2d(dims[-1], 3, 1)
            self.kinds = torch.nn.Parameter(.02 * torch.randn(3, width))
            self.place = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.GELU(), torch.nn.Linear(width, width))
            self.attend, self.norm = torch.nn.MultiheadAttention(width, 4, batch_first=True), torch.nn.LayerNorm(width)
        self.out = torch.nn.Sequential(torch.nn.Linear(D + (width if context else 0), 2048), torch.nn.GELU(), torch.nn.Linear(2048, out))

    def forward(self, last, f, rois, size):
        """last (B, C, h, w): the last backbone map; f (n, D) box features; rois (n, 5): image index and box in pixels of a
        (size x size or letterboxed) picture whose width is `size[1]`, height `size[0]` -> (n, out), kinds (B, 3, h, w) or None"""
        u, kind = self.inner(last, f, rois, size)
        return self.out(u), kind

    def inner(self, last, f, rois, size):
        """what the last layers read: the scaled box feature and the attended context"""
        f = self.scale(f.float())
        if not self.context:
            return f, None
        last = last.float()
        kind = self.kind(last)
        tokens = self.cells(last) + torch.einsum('bkhw,kd->bdhw', torch.softmax(kind, 1), self.kinds)
        h, w = last.shape[2:]
        cy, cx = torch.meshgrid((torch.arange(h, device=f.device) + .5) / h, (torch.arange(w, device=f.device) + .5) / w, indexing='ij')
        b = rois[:, 1:] / torch.tensor([size[1], size[0], size[1], size[0]], device=f.device)
        bw, bh = (b[:, 2] - b[:, 0]).clamp(min=1e-3), (b[:, 3] - b[:, 1]).clamp(min=1e-3)
        rel = torch.stack([(cx.flatten()[None] - (b[:, 0] + b[:, 2])[:, None] / 2) / bw[:, None], (cy.flatten()[None] - (b[:, 1] + b[:, 3])[:, None] / 2) / bh[:, None],
                           bw.log()[:, None].expand(-1, h * w), bh.log()[:, None].expand(-1, h * w)], 2).clamp(-8, 8)
        keys = tokens[rois[:, 0].long()].flatten(2).transpose(1, 2) + self.place(rel)
        a, _ = self.attend(self.query(f)[:, None], keys, keys, need_weights=False)
        return torch.cat([f, self.norm(a[:, 0])], 1), kind


def cell_kinds(shape, j, boxes, hand_j, hand_boxes, with_hands, n):
    """(n, h, w) what every cell is, from boxes (cx, cy, w, h relative): inside an instrument's box, else inside a hand's box,
    else background; UNSURE outside the instrument on a picture whose hands are not known."""
    h, w = shape
    cy, cx = torch.meshgrid((torch.arange(h, device=boxes.device) + .5) / h, (torch.arange(w, device=boxes.device) + .5) / w, indexing='ij')
    out = torch.zeros(n, h, w, dtype=torch.long, device=boxes.device)
    out[~with_hands] = UNSURE

    def paint(at, b, value):
        for i, (x, y, bw, bh) in zip(at.tolist(), b.tolist()):
            out[i][((cx - x).abs() < bw / 2) & ((cy - y).abs() < bh / 2)] = value
    paint(hand_j, hand_boxes, HAND)
    paint(j, boxes, TOOL)
    return out


def pooled(maps, rois, scale):
    r = torchvision.ops.roi_align(maps.float(), rois, 7, scale, 2, True)
    return torch.cat([r.mean((2, 3)), r.amax((2, 3))], 1)


@torch.no_grad()
def features(net, head, items, size, workers=6, reader=None):
    """(boxes, out) the head's feature of every box of [(path, (n, 4) relative boxes)], in order. reader: a fitted linear map
    (see Reader) in place of the head's trained last layers; reader='inner' gives what those layers read."""
    from yolo.cone_native import Boxes
    store, out = {}, []
    hooks = [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]
    for x, b in torch.utils.data.DataLoader(Boxes(items, size), 1, num_workers=workers, collate_fn=lambda v: v[0]):
        if not len(b):
            continue
        x, b = x[None].cuda(), b.cuda()
        net(x)
        rois = torch.cat([torch.zeros(len(b), 1, device='cuda'), b], 1)
        f = torch.cat([pooled(store[i], rois, store[i].shape[3] / x.shape[3]) for i in LAYERS], 1)
        if reader is None:
            out.append(F.normalize(head(store[LAYERS[-1]], f, rois, x.shape[2:])[0], dim=1).cpu())
        else:
            u = head.inner(store[LAYERS[-1]], f, rois, x.shape[2:])[0].double().cpu()
            out.append(u if isinstance(reader, str) else F.normalize(torch.cat([u, torch.ones(len(u), 1, dtype=torch.double)], 1) @ reader, dim=1).float())
    [h.remove() for h in hooks]
    return torch.cat(out) if out else torch.zeros(0, 0)


def load_head(file, dims, out, context):
    head = Head(dims, out, context).cuda()
    if file and os.path.exists(file):
        head.load_state_dict(torch.load(file, map_location='cuda'))
    return head


class Reader:
    """The last step to the teacher's space as a ridge regression, kept as sums over every box seen so far (no images, no
    features): a stream shows one object at a time, and layers trained on it give the answer of the last object for every box.
    The sums count all objects alike."""

    def __init__(self, shrink=.1):
        self.shrink, self.G, self.C = shrink, 0., 0.

    def add(self, u, goal):
        u = torch.cat([u.double(), torch.ones(len(u), 1, dtype=torch.double)], 1)
        self.G, self.C = self.G + u.T @ u, self.C + u.T @ goal.double()

    def fitted(self):
        eye = torch.eye(len(self.G), dtype=torch.double)
        return torch.linalg.solve(self.G + self.shrink * self.G.diagonal().mean() * eye, self.C)


class BayesMemory:
    """The label of a stream as a belief over the classes. Before a frame the belief of the last frame is carried on, with a
    small chance `change` that the object was swapped (then any class is as likely as another); that chance grows when the
    frame looks unlike the one before (cosine of the two box features well under what is usual in this stream). The frame's
    own class probabilities count with exponent `trust` < 1: the frames of a video are no independent witnesses."""

    def __init__(self, n, change=.02, trust=.3):
        self.n, self.change, self.trust = n, change, trust
        self.belief, self.last, self.usual = np.full(n, 1. / n), None, None

    def prior(self, feature=None):
        """the belief before this frame's evidence"""
        change = self.change
        if feature is not None and self.last is not None:
            alike = float(feature @ self.last)
            self.usual = alike if self.usual is None else .9 * self.usual + .1 * alike
            change = change + (1 - change) * float(np.clip((self.usual - alike) / max(self.usual, 1e-6) * 2 - .5, 0, 1))
        if feature is not None:
            self.last = feature
        return (1 - change) * self.belief + change / self.n

    def update(self, prior, p):
        b = prior * np.clip(p, 1e-9, None) ** self.trust
        self.belief = b / b.sum()
        return self.belief


def stream_key(path):
    """(recording, frame) of a file name that ends in _<frame>"""
    stem = os.path.splitext(os.path.basename(path))[0]
    head, _, frame = stem.rpartition('_')
    return (head, int(frame)) if frame.isdigit() else (stem, 0)


def along_streams(paths, found, p, f):
    """class probabilities of the boxes with the belief of their stream: paths of the frames, found[i] (n_i, 6) boxes of frame i
    with the score last, p (boxes, classes), f (boxes, D) unit features, all in the order of `found`. A frame's evidence is its
    most confident box; every box of the frame is read as (belief before the frame) x (its own probabilities). Online: a frame
    never sees later ones."""
    out, start, memories = p.copy(), np.cumsum([0] + [len(b) for b in found]), {}
    for i in sorted(range(len(paths)), key=lambda i: stream_key(paths[i])):
        if not len(found[i]):
            continue
        rows = slice(start[i], start[i + 1])
        memory = memories.setdefault(stream_key(paths[i])[0], BayesMemory(p.shape[1]))
        top = start[i] + int(np.argmax(found[i][:, 5]))
        prior = memory.prior(f[top].numpy() if f is not None else None)
        memory.update(prior, p[top])
        q = p[rows] * prior
        out[rows] = q / q.sum(1, keepdims=True)
    return out
