"""One new layer (convolution, batch norm, SiLU) on top of a frozen layer c: where does carrying cones through the known weights break?

  before  box features taken before the activation: the layer is affine there, so ray -> W ray + b should be exact
  after   box features after the activation, cones of box averages pushed through the whole layer
  patch   after the activation, but the cones describe 3 x 3 patches inside the boxes (8 rays per class, one pooled spread): 16 x 16 draws
          per class are pushed, averaged in groups of 16 as a box would be
Old classes only from stored cones; new classes from real features. Naming of labelled test boxes of the old datasets; R2 of class means.
"""
import json
import sys

from oracle_features_collect import SETS, Load, network, sample
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.cluster import KMeans

from yolo.crop_memory import CropMemory
from yolo.data import DataManager

data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
D = torch.load('logs/oracle_features/features.pt', weights_only=False)
y = D['label'].numpy()
origin, train = np.array([d for d, _ in D['origin']]), np.array([p for _, p in D['origin']]) == 'train'
nets, cases = {t: list(network(f'finetune{t}').model) for t in (1, 2, 3)}, [(2, 4), (2, 6), (3, 4), (3, 6)]
roi, patch, owner, gen = {}, {}, {}, torch.Generator(device='cuda').manual_seed(0)
with torch.no_grad():
    for (d, part), v in sample(data).items():
        for x, b, q in torch.utils.data.DataLoader(Load(v), 1, num_workers=4, collate_fn=lambda z: z[0]):
            x, b = x[None].cuda(), b.cuda()
            for t in (1, 2):
                h = x
                for i in range(7):
                    h = nets[t][i](h)
                    if (t + 1, i) in cases:
                        m, s = nets[t + 1][i + 1], h.shape[3] / x.shape[3]
                        pre = m.bn(m.conv(h))
                        mean = lambda o: torchvision.ops.roi_align(o, [b], 7, o.shape[3] / x.shape[3], 2, True).mean((2, 3)).cpu()
                        for k, o in (('in', h), ('before', pre), ('after', m.act(pre.clone()))):
                            roi.setdefault((t + 1, i, k), []).append(mean(o))
                        if part == 'train' and d in SETS[:t]:
                            j = torch.arange(len(b), device='cuda').repeat_interleave(9)
                            p = (b[j, :2] + torch.rand(len(j), 2, generator=gen, device='cuda') * (b[j, 2:] - b[j, :2])) * s
                            c, r = p[:, 0].long().clamp(0, h.shape[3] - 1), p[:, 1].long().clamp(0, h.shape[2] - 1)
                            u = F.unfold(h, 3, padding=1)[0].view(-1, h.shape[2], h.shape[3])
                            patch.setdefault((t + 1, i), []).append(u[:, r, c].T.cpu())
                            owner.setdefault((t + 1, i), []).append(q[j.cpu()])
        print(d, part, flush=True)
roi = {k: torch.cat(v).double() for k, v in roi.items()}
T = torch.from_numpy


def cones(z, lab):
    """per class rays with weights, and the root of the pooled spread around them"""
    out, left = {}, []
    for q in np.unique(lab):
        v = z[lab == q]
        km = KMeans(min(8, len(v)), n_init=2, random_state=0).fit(v)
        out[q] = km.cluster_centers_, np.bincount(km.labels_, minlength=len(km.cluster_centers_)) / len(v)
        left.append(v - km.cluster_centers_[km.labels_])
    val, vec = np.linalg.eigh(np.cov(np.concatenate(left).T))
    return out, vec * np.sqrt(np.clip(val, 0, None))


def draw(store, n, rng):
    c, root = store
    return T(np.concatenate([r[rng.choice(len(r), n, p=w)] + rng.standard_normal((n, len(root))) @ root.T for r, w in c.values()])), np.repeat(list(c), n)


def accuracy(parts, test, sets):
    m, out = CropMemory(test.shape[1], 8), []
    for x, q in parts:
        m.write(x, q)
    known = sorted(m.means)
    for d in sets:
        k = ~train & (origin == d) & np.isin(y, known)
        hit = np.array(known)[m.probabilities(test[T(k)], known)['fused'].argmax(1)] == y[k]
        out.append(round(100 * float(np.mean([hit[y[k] == c].mean() for c in np.unique(y[k])])), 1))
    return out


result = {}
for t, c in cases:
    olds, rng, m = SETS[:t - 1], np.random.default_rng(0), nets[t][c + 1]
    is_old, is_new = train & np.isin(origin, olds), train & (origin == SETS[t - 1])
    W, b0 = m.conv.weight.double().cpu(), m.bn
    scale = (b0.weight / (b0.running_var + b0.eps).sqrt()).double().cpu()
    A, s = W.sum((2, 3)) * scale[:, None], b0.bias.double().cpu() - b0.running_mean.double().cpu() * scale
    act = torch.nn.functional.silu
    assert isinstance(m.act, torch.nn.SiLU) and m.conv.groups == 1 and m.conv.bias is None
    x, q = draw(cones(roi[t, c, 'in'][T(is_old)].numpy(), y[is_old]), 40, rng)
    pushed = x @ A.T + s
    px, pq = draw(cones(torch.cat(patch[t, c]).numpy(), torch.cat(owner[t, c]).numpy()), 256, rng)
    lin = (px @ (W.flatten(1) * scale[:, None]).T + s).view(-1, 16, len(A)).mean(1)
    po = act(px @ (W.flatten(1) * scale[:, None]).T + s).view(-1, 16, len(A)).mean(1)
    pq = pq[::16]
    # why box averages fail: the real patches of the old boxes through the linear part, with their 9 cells as they are / all set to the patch mean
    real = torch.cat(patch[t, c]).double()
    flat = real.view(len(real), -1, 9).mean(2, keepdim=True).expand(-1, -1, 9).flatten(1)
    lab, Wf = torch.cat(owner[t, c]).numpy(), (W.flatten(1) * scale[:, None]).T
    target = torch.stack([roi[t, c, 'before'][T(is_old & (y == k))].mean(0) for k in np.unique(lab)])
    why = {n: round(float(1 - (torch.stack([(v @ Wf + s)[T(lab == k)].mean(0) for k in np.unique(lab)]) - target).pow(2).sum() / (target - target.mean(0)).pow(2).sum()), 3) for n, v in (('cells as they are', real), ('cells averaged', flat))}
    result[f'{t} {c} why'] = why
    print(f'\n## detector {t - 1}->{t}, frozen to layer {c}, new layer {c + 1}; old classes of {"/".join(olds)}; linear part, class means R2: {why}')
    for name, where, v, l in (('before activation', 'before', pushed, q), ('before, patch cones', 'before', lin, pq), ('after, box cones', 'after', act(pushed), q), ('after, patch cones', 'after', po, pq)):
        z = roi[t, c, where]
        cl = np.unique(l)
        m1, m2 = torch.stack([v[T(l == k)].mean(0) for k in cl]), torch.stack([z[T(is_old & (y == k))].mean(0) for k in cl])
        fresh = (z[T(is_new)], y[is_new])
        r = result[f'{t} {c} {name}'] = dict(pushed=accuracy([(v, l), fresh], z, olds), rebuilt=accuracy([(z[T(is_old)], y[is_old]), fresh], z, olds), r2=round(float(1 - (m1 - m2).pow(2).sum() / (m2 - m2.mean(0)).pow(2).sum()), 3))
        print(f"{name:<20} pushed {'/'.join(map(str, r['pushed'])):>10}   rebuilt {'/'.join(map(str, r['rebuilt'])):>10}   class means R2 {r['r2']}", flush=True)
json.dump(result, open('logs/dimension_study/cone_push_patch.json', 'w'), indent=1)
