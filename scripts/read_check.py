"""GC6D: where should a cone read? Features of true boxes from one detector with class names, taken at several places, named by cones and by a linear layer.
    CUDA_VISIBLE_DEVICES=1 python scripts/read_check.py <weights of a detector with class names> [test images] [train images per task]
box 4,6,8 = as cone-native now; branch = last layer before the class scores: at the point that predicts the box, mean of its best 5 points, mean over the box"""
import sys, numpy as np, torch, torch.nn.functional as F, torchvision
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo.cone_native import Boxes, ConeMemory, LAYERS, pooled
from yolo.data import DataManager
from yolo.evaluation import box_iou
nt, nr = (int(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (350, 150)
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); T = d.nb_tasks; g = np.random.default_rng(0)
pick = lambda x, n: [x[i] for i in g.permutation(len(x))[:n]]
split = lambda items: ([(p, np.array([v[1:] for v in b])) for p, b in items], np.array([v[0] for _, b in items for v in b]))
te = split(pick([x for x in d.test if x[1]], nt)); tr = split([x for t in range(T) for x in pick([x for x in d.task_images(t)[0] if x[1]], nr)])
net = YOLO(sys.argv[1]).model.float().cuda().eval(); head = net.model[-1]; store = {}
for i in LAYERS: net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o))
for i in range(head.nl): head.cv3[i][1].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(('b', i), o))

@torch.no_grad()
def read(items):
    out = {k: [] for k in ('box 4,6,8', 'branch, one point', 'branch, best 5 points', 'branch, mean of box')}; own = []
    for x, b in torch.utils.data.DataLoader(Boxes(items, 640), 1, num_workers=5, collate_fn=lambda v: v[0]):
        b = b.float().cuda(); y = net(x[None].cuda())[0][0].T                      # (points, 4 + classes): xywh, scores
        s, c = y[:, 4:].max(1); q = torch.cat([y[:, :2] - y[:, 2:4] / 2, y[:, :2] + y[:, 2:4] / 2], 1)
        iou = torchvision.ops.box_iou(b, q); rank = torch.where(iou >= .5, s[None], iou - 1)      # no box there: the nearest one
        top = rank.topk(5, 1); B = torch.cat([store['b', i][0].flatten(1) for i in range(head.nl)], 1).T
        w = torch.where(iou.gather(1, top.indices) >= .5, s[top.indices], torch.zeros(())
                        .cuda()); w[:, 0] = w[:, 0].clamp(min=1e-6)
        out['box 4,6,8'].append(torch.cat([pooled(store[i], [b], store[i].shape[3] / x.shape[2]) for i in LAYERS], 1).cpu())
        out['branch, one point'].append(B[top.indices[:, 0]].cpu()); out['branch, best 5 points'].append(((B[top.indices] * w[..., None]).sum(1) / w.sum(1, keepdim=True)).cpu())
        lev = torch.bucketize((b[:, 2:] - b[:, :2]).amax(1), torch.tensor([96., 192.]).cuda()); f = torch.zeros(len(b), B.shape[1]).cuda()
        for i in range(head.nl):
            if (lev == i).any(): f[lev == i] = torchvision.ops.roi_align(store['b', i].float(), [b[lev == i]], 7, 1 / float(head.stride[i]), 2, True).mean((2, 3))
        out['branch, mean of box'].append(f.cpu()); own.append(c[top.indices[:, 0]].cpu())
    return {k: torch.cat(v) for k, v in out.items()}, torch.cat(own).numpy()

def linear(a, y, b, steps=1500):
    torch.manual_seed(0); m, s = a.mean(0), a.std(0).clamp(min=1e-4); a, b, y = ((a - m) / s).cuda(), ((b - m) / s).cuda(), torch.tensor(y).cuda()
    l = torch.nn.Linear(a.shape[1], 200).cuda(); o = torch.optim.AdamW(l.parameters(), 1e-2, weight_decay=.05); q = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    for _ in range(steps):
        i = torch.randint(len(a), (512,)).cuda(); loss = F.cross_entropy(l(F.dropout(a[i], .2)), y[i], label_smoothing=.1); o.zero_grad(); loss.backward(); o.step(); q.step()
    with torch.no_grad(): return l(b).argmax(1).cpu().numpy()
A, B = read(tr[0]), read(te[0]); print(f"own class scores at that point: {100*(B[1] == te[1]).mean():.1f} %  ({len(te[1])} test boxes)", flush=True)
for k in A[0]:
    m = ConeMemory(); m.write(A[0][k], tr[1]); cl = np.array(sorted(m.means)); p = m.probabilities(B[0][k], list(cl))
    print(f'{k:24s} cones {100*(cl[p["fused"].argmax(1)] == te[1]).mean():.1f} %   class means {100*(cl[p["mean"].argmax(1)] == te[1]).mean():.1f} %   linear layer {100*(linear(A[0][k], tr[1], B[0][k]) == te[1]).mean():.1f} %   ({A[0][k].shape[1]} numbers)', flush=True)
