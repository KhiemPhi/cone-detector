"""Ways of turning cone probabilities into detection scores, compared on validation pictures of held-out scenes (the head and its cones never saw them).
python scripts/cell_scoring.py <config> <run dir> <saved held-out head> <T>"""
import sys, os, re, numpy as np, torch, torchvision
sys.path[:0] = ['.', 'scripts']
from concurrent.futures import ProcessPoolExecutor
from ultralytics import YOLO
from yolo.cone_native import LAYERS, Boxes, ConeMemory, predict
from yolo.data import DataManager
from yolo.evaluation import score
from cell_probe import CellHead
from cell_stream import part, mean_max
from cell_cache import scene_of
import main_yolo
def table(found, p, seen, a=1., b=1., top=3, alone=0.):
    """score = box ** a * p ** b; alone: a class that another box of the picture claims more strongly is worth less here (power of own / strongest claim)"""
    out, j = [], 0
    for f in found:
        n = p[j:j + len(f)]; j += len(f)
        if not len(f): out.append(np.zeros((0, 6))); continue
        v = f[:, 5:6] ** a * n ** b
        if alone: c = f[:, 5:6] * n; v = v * (c / c.max(0, keepdims=True).clip(1e-12)) ** alone
        t = np.argsort(-v, 1)[:, :top]; r = np.repeat(f, top, 0).astype(float); r[:, 0] = np.array(seen)[t].ravel(); r[:, 5] = np.take_along_axis(v, t, 1).ravel(); out.append(r)
    return out
def mix(ph, pb, w, heat=1.): v = (w * np.log(ph + 1e-12) + (1 - w) * np.log(pb + 1e-12)) / heat; v = np.exp(v - v.max(1, keepdims=True)); return v / v.sum(1, keepdims=True)
def job(a): name, found, p, kw, truth, seen, tasks = a; r = score(table(found, p, seen, **kw), truth, tasks); return name, r['mAP50'], r['mAP50_by_task']
if __name__ == '__main__':
    config, run, file, T = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); s = main_yolo.load_settings(['--config', config]); d = DataManager(s); q = torch.load(file, map_location='cpu', weights_only=False)[T]
    m = ConeMemory(); m.__dict__.update(q['memory']); D = q['settings']['dim']; seen = sorted(m.means)
    u = np.unique([scene_of(p) for t in range(10) for p, b in d.task_images(t)[0] if b]); held = set(np.random.default_rng(0).permutation(u)[:len(u) // 5].tolist()); items = [x for t in range(T) for x in d.task_images(t)[1] if x[1] and scene_of(x[0]) in held]
    w = f'{run}/runs/task{T}/weights/last.pt'; found = predict(YOLO(w), items, s); net = YOLO(w).model.float().cuda().eval(); head = CellHead(q['settings']['kind'], D).cuda().eval(); head.load_state_dict(q['net']); store, B, H = {}, [], []; [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]
    with torch.no_grad():
        for x, b in torch.utils.data.DataLoader(Boxes([(p, f[:, 1:5]) for (p, _), f in zip(items, found)], int(os.environ.get('NAME_SIZE', 640))), 1, num_workers=5, collate_fn=lambda v: v[0]):
            if len(b): net(x[None].cuda()); c = torch.cat([torchvision.ops.roi_align(store[i].float(), [b.float().cuda()], 7, store[i].shape[3] / x.shape[2], 2, True) for i in LAYERS], 1); B.append(mean_max(c).cpu()); H.append(head(c).cpu())
    pb, ph = part(m, slice(D, None)).probabilities(torch.cat(B).double(), seen)['fused'], part(m, slice(0, D)).probabilities(torch.cat(H).double(), seen)['fused']; truth = [np.array(b, float).reshape(-1, 5) for _, b in items]; tasks = d.tasks[:T]
    print(len(items), 'pictures', len(held), 'scenes held out', flush=True); base = mix(ph, pb, .5)
    tries = {'as now': (base, {}), 'box average only': (pb, {}), 'head only': (ph, {})}
    tries.update({f'head weight {v}': (mix(ph, pb, v), {}) for v in (.7, .85)}); tries.update({f'temperature {v}': (mix(ph, pb, .5, v), {}) for v in (.25, .5, .7)}); tries.update({f'box power {v}': (base, dict(a=v)) for v in (.5, 2.)})
    tries.update({f'top {v}': (base, dict(top=v)) for v in (1, 10)}); tries.update({f'claimed once {v}': (base, dict(alone=v)) for v in (.5, 1.)}); tries['temperature .5, claimed once 1'] = (mix(ph, pb, .5, .5), dict(alone=1.))
    with ProcessPoolExecutor(6) as ex:
        for n, v, by in ex.map(job, [(n, found, p, kw, truth, seen, tasks) for n, (p, kw) in tries.items()]): print(f'T={T} {n:32s} {v:.1f}  {[x if x is None else round(x) for x in by]}', flush=True)
