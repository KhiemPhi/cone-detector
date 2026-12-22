"""Which box feature names best? Rebuilt cones on the detector after task T, naming of test boxes. CPU."""
import os, sys
exec(open('scripts/native_diagnose.py').read().split("test, ytest = pick")[0].replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", "'.'"))
ALL = (4, 6, 8, 9, 10, 13, 16, 19, 22)

@torch.no_grad()
def grids(m, items):
    """{layer: (boxes, C, 2, 2) of a 6 x 6 RoIAlign pooled to 2 x 2}, and max"""
    store, out, mx = {}, {i: [] for i in ALL}, {i: [] for i in ALL}
    hooks = [m.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in ALL]
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=6, collate_fn=lambda v: v[0]):
        m(x[None])
        for i in ALL:
            r = torchvision.ops.roi_align(store[i], [b], 6, store[i].shape[3] / x.shape[2], 2, True)
            out[i].append(torch.nn.functional.avg_pool2d(r, 3)), mx[i].append(r.amax((2, 3)))
    [h.remove() for h in hooks]
    return {i: torch.cat(v) for i, v in out.items()}, {i: torch.cat(v) for i, v in mx.items()}

test, ytest = pick(data.test, 600)
seen = data.seen(T - 1)
k = np.isin(ytest, seen)
train = [pick(data.task_images(t)[0], 600) for t in range(T)]
m = net(T)
gt, tr = grids(m, test), [grids(m, it) for it, _ in train]
mean = lambda g, L: torch.cat([g[0][i].mean((2, 3)) for i in L], 1)
grid = lambda g, L: torch.cat([g[0][i].flatten(1) for i in L], 1)
both = lambda g, L: torch.cat([torch.cat([g[0][i].mean((2, 3)), g[1][i]], 1) for i in L], 1)
for name, f, L in (('mean, layers 4,6,8,9 (run)', mean, (4, 6, 8, 9)), ('mean, 4,6,8', mean, (4, 6, 8)), ('mean, 6,8,10', mean, (6, 8, 10)), ('mean, neck 16,19,22', mean, (16, 19, 22)), ('mean, 4,6,8 + neck', mean, (4, 6, 8, 16, 19, 22)),
                   ('mean, all nine', mean, ALL), ('mean and max, 4,6,8', both, (4, 6, 8)), ('2 x 2 grid, 4,6,8', grid, (4, 6, 8)), ('2 x 2 grid, 6,8', grid, (6, 8)), ('2 x 2 grid, 8', grid, (8,))):
    mem = cn.ConeMemory()
    for v, (_, y) in zip(tr, train):
        mem.write(f(v, L), y)
    a = accuracy(mem, f(gt, L)[k], ytest[k], seen)
    print(f'{name:<28} {f(gt, L).shape[1]:>5} dims  fused {a["fused"]} mean {np.mean(a["fused"]):.1f}   means only {np.mean(a["mean"]):.1f}', flush=True)
