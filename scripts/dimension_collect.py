"""Paired channel values before and after a task, at the same points on objects.    python scripts/dimension_collect.py [gpu]

For both runs (finetune, ours) and transitions 1->2, 2->3 of the stream hand -> CORe50 -> GC6D, and for every layer:
  old, new  output of the layer in the detector before / after the task
  local     NEW layer applied to the OLD inputs: change made by the layer itself; new - local is inherited from the layers before it
  norm      OLD layer with only the batch-norm scale, offset and statistics of the new one, on the OLD inputs
Points: 16 per image inside labelled boxes. Also simple visual properties of every labelled box, in the order of logs/oracle_features/features.pt.
"""
import copy
import os
import sys
import time

from oracle_features_collect import SETS, Load, network, sample      # sets the GPU from argv[1]
import numpy as np
import torch

from yolo.data import DataManager

POINTS, N = 16, dict(train=500, test=300)
data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
items = sample(data)


class Properties(torch.utils.data.Dataset):
    def __init__(self, v):
        self.load = Load(v)

    def __len__(self):
        return len(self.load)

    def __getitem__(self, i):
        x, b, _ = self.load[i]
        H, W = x.shape[1:]
        grey = (x * torch.tensor([.299, .587, .114])[:, None, None]).sum(0)
        gx, gy = torch.zeros_like(grey), torch.zeros_like(grey)
        gx[:, 1:-1], gy[1:-1] = grey[:, 2:] - grey[:, :-2], grey[2:] - grey[:-2]
        out = []
        for x1, y1, x2, y2 in b.tolist():
            s = slice(int(y1), max(int(y2), int(y1) + 2)), slice(int(x1), max(int(x2), int(x1) + 2))
            r, g, bl = (float(x[c][s].mean()) for c in range(3))
            c = x[(slice(None), *s)]
            w, h = x2 - x1, y2 - y1
            out.append([float(grey[s].mean()), r - g, bl - (r + g) / 2, float((c.max(0)[0] - c.min(0)[0]).mean()), float(grey[s].std()), float(gx[s].abs().mean() + gy[s].abs().mean()),
                        float(gx[s].abs().mean() - gy[s].abs().mean()), np.log(w * h), np.log(w / h), (x1 + x2) / 2 / W, (y1 + y2) / 2 / H])
        return torch.tensor(out, dtype=torch.float32)


PROPS = ['brightness', 'red-green', 'blue-yellow', 'saturation', 'contrast', 'edge strength', 'edge direction', 'size', 'aspect', 'x position', 'y position']
props = torch.cat([p for v in items.values() for p in torch.utils.data.DataLoader(Properties(v), 1, num_workers=8, collate_fn=lambda z: z[0])])
print('properties', tuple(props.shape), flush=True)

nets = {f'{r}{t}': network(f'{r}{t}') for r in ('finetune', 'ours') for t in (1, 2, 3)}
layers = [i for i, m in enumerate(nets['ours1'].model) if type(m).__name__ not in ('Concat', 'Upsample', 'Detect')]
pairs = [(r, t) for r in ('finetune', 'ours') for t in (2, 3)]
norm = {}
for r, t in pairs:
    for i in layers:
        m = copy.deepcopy(nets[f'{r}{t - 1}'].model[i])
        new = dict(nets[f'{r}{t}'].model[i].named_modules())
        for k, v in m.named_modules():
            if isinstance(v, torch.nn.BatchNorm2d):
                v.load_state_dict(new[k].state_dict())
        norm[r, t, i] = m.eval()


def forward(net, x):
    """all outputs and the input of every layer"""
    y, given = {}, {}
    for i, m in enumerate(list(net.model)[:-1]):
        f = m.f if isinstance(m.f, list) else [m.f]
        v = [x if i + j < 0 else y[i + j] if j < 0 else y[j] for j in f]
        given[i] = v if isinstance(m.f, list) else v[0]
        y[i] = m(given[i])
    return y, given


out, where, rng, start = {}, [], torch.Generator(device='cuda').manual_seed(1), time.time()
with torch.no_grad():
    for (d, part), v in items.items():
        v = [v[i] for i in np.linspace(0, len(v) - 1, min(N[part], len(v))).astype(int)]
        for n, (x, b, c) in enumerate(torch.utils.data.DataLoader(Load(v), 1, num_workers=4, collate_fn=lambda z: z[0])):
            x, b = x[None].cuda(), b.cuda()
            H, W = x.shape[2:]
            j = torch.randint(len(b), (POINTS,), generator=rng, device='cuda')
            p = b[j, :2] + torch.rand(POINTS, 2, generator=rng, device='cuda') * (b[j, 2:] - b[j, :2])
            ran = {k: forward(net, x) for k, net in nets.items()}
            take = lambda o: o[0][:, (p[:, 1] * o.shape[2] / H).long().clamp(0, o.shape[2] - 1), (p[:, 0] * o.shape[3] / W).long().clamp(0, o.shape[3] - 1)].T.half().cpu()
            for k in nets:
                for i in layers:
                    out.setdefault((k, i), []).append(take(ran[k][0][i]))
            for r, t in pairs:
                for i in layers:
                    given = ran[f'{r}{t - 1}'][1][i]
                    out.setdefault(('local', r, t, i), []).append(take(nets[f'{r}{t}'].model[i](given)))
                    out.setdefault(('norm', r, t, i), []).append(take(norm[r, t, i](given)))
            where += [(d, part, n, int(q)) for q in c[j.cpu()]]
        print(d, part, len(v), f'{(time.time() - start) / 60:.1f} min', flush=True)
torch.save(dict(points={k: torch.cat(v) for k, v in out.items()}, where=where, layers=layers, props=props, prop_names=PROPS), 'logs/dimension_study/points.pt')
