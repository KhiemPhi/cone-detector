"""What a cone head beside a finished detector would see, cached: python scripts/side_cache.py <run dir> <out dir> <task> [<task> ...]
Per task t (0-based inside): training boxes of the task (views: plain, mirrored, other size) seen by detector t and by detector t-1 at the same points,
and validation boxes of all tasks so far seen by detector t. For task 10 also training boxes of all tasks (upper limit only).
A box is its 3 best predicting points, each as a 5 x 5 neck patch (what the head's two 3 x 3 convolutions cover), plus the box average."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo import cone_head
from yolo.cone_native import LAYERS, Boxes, pooled
from yolo.data import DataManager
N, POINTS = int(os.environ.get('N', 1500)), 3

def patches(maps, img, at):
    """(n, points) -> level, and per level the patches and which (box, point) they belong to"""
    out, start = [], 0
    for m in maps:
        h, w = m.shape[2:]; own = ((at >= start) & (at < start + h * w)).nonzero(); k = at[own[:, 0], own[:, 1]] - start
        p = torch.nn.functional.pad(m, (2, 2, 2, 2)); g = torch.arange(5, device=m.device)
        r, c = (k // w)[:, None, None] + g[None, :, None], (k % w)[:, None, None] + g[None, None, :]
        out.append((p[img[own[:, 0]][:, None, None], :, r, c].permute(0, 3, 1, 2).half().cpu(), own.int().cpu())); start += h * w
    return out

class Seen:
    def __init__(self, net):
        self.net, self.tap, self.store = net, cone_head.Tap(net), {}
        for i in LAYERS: net.model[i].register_forward_hook(lambda _, a, o, i=i: self.store.__setitem__(i, o))
    def __call__(self, x): self.net(x); return self

@torch.no_grad()
def cache(nets, items, views):
    """items [(path, boxes with class)] -> per net {'levels', 'weight', 'box', }, labels"""
    out, y = [dict(levels=[[], [], []], weight=[], box=[]) for _ in nets], []; done = 0
    for size, flip in views:
        bare = [(p, np.array([v[1:] for v in b])) for p, b in items]
        load = torch.utils.data.DataLoader(Boxes(bare, size), 16, num_workers=5, collate_fn=lambda v: v); k = 0
        for part in load:
            shapes = {tuple(x.shape) for x, _ in part}; groups = [[i for i, (x, _) in enumerate(part) if tuple(x.shape) == s] for s in shapes]
            for g in groups:
                x = torch.stack([part[i][0] for i in g]).cuda(); W = x.shape[3]
                rois = torch.cat([torch.cat([torch.full((len(part[i][1]), 1), float(n)), part[i][1].float()], 1) for n, i in enumerate(g)]).cuda()
                if flip: x = x.flip(3); rois[:, [1, 3]] = W - rois[:, [3, 1]]
                y += [v[0] for i in g for v in items[k + i][1]]
                for s in nets: s(x)
                at, w = cone_head.points_of(rois, *nets[0].tap.predictions(), POINTS)
                for s, o in zip(nets, out):
                    for l, (p, own) in enumerate(patches(s.tap.maps, rois[:, 0].long(), at)): own[:, 0] += done; o['levels'][l].append((p, own))
                    o['weight'].append(w.half().cpu()); o['box'].append(torch.cat([pooled(s.store[i], rois, s.store[i].shape[3] / W) for i in LAYERS], 1).half().cpu())
                done += len(rois)
            k += len(part)
    for o in out:
        o['levels'] = [(torch.cat([a for a, _ in l]), torch.cat([b for _, b in l])) for l in o['levels']]; o['weight'], o['box'] = torch.cat(o['weight']), torch.cat(o['box'])
    return out, torch.tensor(y)

if __name__ == '__main__':
    run, dest, tasks = sys.argv[1], sys.argv[2], [int(v) - 1 for v in sys.argv[3:]]; os.makedirs(dest, exist_ok=True)
    d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10'))
    net = lambda t: Seen(YOLO(f'{run}/runs/task{t + 1}/weights/last.pt').model.float().cuda().eval())
    def some(items, n, seed): items = [x for x in items if x[1]]; return [items[i] for i in np.sort(np.random.default_rng(seed).permutation(len(items))[:n])]
    for t in tasks:
        c = time.time(); new = net(t); nets = [new] + ([net(t - 1)] if t else [])
        o, y = cache(nets, some(d.task_images(t)[0], N, t), [(640, 0), (640, 1), (512 if t % 2 else 800, 0)])
        v, vy = cache([new], sum([some(d.task_images(i)[1], 80, i) for i in range(t + 1)], []), [(640, 0)])
        r = dict(new=o[0], old=o[1] if t else None, y=y, val=v[0], val_y=vy)
        if t == d.nb_tasks - 1: a, ay = cache([new], sum([some(d.task_images(i)[0], 500, i) for i in range(t + 1)], []), [(640, 0), (640, 1)]); r.update(all=a[0], all_y=ay)
        torch.save(r, f'{dest}/task{t + 1}.pt'); print(f'task {t + 1}: {len(y)} training boxes, {len(vy)} validation boxes, {os.path.getsize(f"{dest}/task{t + 1}.pt") / 2**30:.1f} GB, {time.time() - c:.0f} s', flush=True)
