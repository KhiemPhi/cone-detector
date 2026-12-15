"""Protected weight updates. For every trainable convolution of the backbone and FPN, and for both layers of the box head, the
uncentred second moment of the layer's input is accumulated over the tasks. While a new task is learned, every update is projected
off the leading input directions, those that hold a share `energy` of the input energy of the earlier tasks."""
import logging

import numpy as np
import torch

from models.faster_rcnn import build, protected_layers, read
from utils.toolkit import amp


@torch.no_grad()
def accumulate_moments(moments, weights, items, args, n_classes, n_images=1000):
    """adds the second moments of the detector `weights` on at most n_images images of the task just learned"""
    m = build(args, n_classes, compiled=False)
    m.load_state_dict(weights)
    m.eval()

    def conv_hook(name, layer):
        def f(_, inp):
            for x in inp[0].detach().float():   # one image at a time (GPU memory)
                u = torch.nn.functional.unfold(x[None], layer.kernel_size, dilation=layer.dilation, padding=layer.padding, stride=layer.stride)[0].T
                if layer.bias is not None:
                    u = torch.cat([u, torch.ones(len(u), 1, device=u.device)], 1)
                moments[name] = moments.get(name, 0) + (u.T @ u).double()
        return f

    def linear_hook(name):
        def f(_, inp):   # on the CPU: 12545 x 12545 for fc6
            u = inp[0].detach().float().cpu()
            u = torch.cat([u, torch.ones(len(u), 1)], 1)
            moments[name] = moments.get(name, 0) + (u.T @ u).double()
        return f

    for name, layer in protected_layers(m).items():
        layer.register_forward_pre_hook(conv_hook(name, layer) if isinstance(layer, torch.nn.Conv2d) else linear_hook(name))
    ix = np.random.default_rng(0).permutation(len(items))[:n_images]
    for k in range(0, len(ix), 4):
        with amp():
            il, _ = m.transform([read(items[i][0]) for i in ix[k:k + 4]])
            fm = m.backbone(il.tensors)
            boxes = [p[:300].float() for p in m.rpn(il, fm)[0]]
            m.roi_heads.box_head(m.roi_heads.box_roi_pool(fm, boxes, il.image_sizes))
    del m
    torch.cuda.empty_cache()


def _flat(layer):
    w = layer.weight.detach().flatten(1)
    return w.clone() if layer.bias is None else torch.cat([w, layer.bias.detach()[:, None]], 1)


class Projection:
    def __init__(self, m, moments, energy):
        layers, self.parts, share = protected_layers(m), [], []
        for name, moment in moments.items():
            ev, U = torch.linalg.eigh(moment.cpu())
            ev, U = ev.flip(0).clamp(min=0), U.flip(1).float()
            cumulative = (ev.cumsum(0) / ev.sum()).float()
            k = min(int(torch.searchsorted(cumulative, torch.tensor(energy))) + 1, U.shape[1])
            self.parts.append((layers[name], U[:, :k].contiguous().to(next(m.parameters()).device)))
            share.append(k / U.shape[1])
        logging.info(f'projection: energy {energy}, protected share of the input directions {np.mean(share):.3f} (mean over {len(share)} layers)')

    def before_step(self):
        self.old = [_flat(layer) for layer, _ in self.parts]

    @torch.no_grad()
    def after_step(self):
        """the whole step (momentum and weight decay included) is projected"""
        for (layer, U), w0 in zip(self.parts, self.old):
            d = _flat(layer) - w0
            w = w0 + d - (d @ U) @ U.T
            n = layer.weight[0].numel()
            layer.weight.copy_(w[:, :n].reshape(layer.weight.shape))
            if layer.bias is not None:
                layer.bias.copy_(w[:, -1])
