"""Where the remaining AP is lost at task T on the test set (diagnosis only, nothing is chosen from it): python scripts/cell_diag.py <config> <run dir> <saved head> <T>"""
import sys, os, numpy as np, torch, torchvision
sys.path[:0] = ['.', 'scripts']
from concurrent.futures import ProcessPoolExecutor
from ultralytics import YOLO
from yolo.cone_native import LAYERS, Boxes, ConeMemory, name_boxes, predict
from yolo.data import DataManager
from yolo.evaluation import score
from cell_probe import CellHead
from cell_stream import part, mean_max
import main_yolo
config, run, file, T = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); s = main_yolo.load_settings(['--config', config]); d = DataManager(s); q = torch.load(file, map_location='cpu', weights_only=False)[T]
def memory(state): m = ConeMemory(); m.__dict__.update(state); return m
old, m, D = memory(torch.load(f'{run}/memory_task{T}.pt', weights_only=False)), memory(q['memory']), q['settings']['dim']; seen = [c for c in d.seen(T - 1) if c in old.means]
net = YOLO(f'{run}/runs/task{T}/weights/last.pt').model.float().cuda().eval(); head = CellHead(q['settings']['kind'], D).cuda().eval(); head.load_state_dict(q['net']); store = {}; [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]
@torch.no_grad()
def names(boxes):
    F, H = [], []
    for x, b in torch.utils.data.DataLoader(Boxes([(p, f[:, 1:5]) for (p, _), f in zip(d.test, boxes)], s['image_size']), 1, num_workers=6, collate_fn=lambda v: v[0]):
        if not len(b): continue
        net(x[None].cuda()); c = torch.cat([torchvision.ops.roi_align(store[i].float(), [b.float().cuda()], 7, store[i].shape[3] / x.shape[2], 2, True) for i in LAYERS], 1); F.append(torch.cat([mean_max(v) for v in c.split([store[i].shape[1] for i in LAYERS], 1)], 1).cpu()); H.append(head(c).cpu())
    g = np.sqrt(old.probabilities(torch.cat(F).double(), seen)['fused'] * part(m, slice(0, D)).probabilities(torch.cat(H).double(), seen)['fused']); return g / g.sum(1, keepdims=True)
def iou(a, b): return torchvision.ops.box_iou(torch.from_numpy(a), torch.from_numpy(b)).numpy()
truth = [np.array([v for v in g if v[0] in seen], float).reshape(-1, 5) for g in d.ground_truth]
def job(a): return a[0], score(a[1], d.ground_truth, d.tasks[:T])
if __name__ == '__main__':
    found = predict(YOLO(f'{run}/runs/task{T}/weights/last.pt'), d.test, s); p = names(found); exact = [np.c_[g, np.ones(len(g))] for g in truth]; pt = names(exact)
    sets, j = dict(method=name_boxes(found, p, seen), true_boxes=name_boxes(exact, pt, seen)), 0
    told, once, near = [], [], []
    for f, g in zip(found, truth):
        n = p[j:j + len(f)]; j += len(f); e = iou(f[:, 1:5].astype(float), g[:, 1:]) if len(g) and len(f) else np.zeros((len(f), 1)); ok = e.max(1) >= .5 if len(f) else np.zeros(0, bool); r = np.repeat(f, 3, 0); top = np.argsort(-n, 1)[:, :3]
        r[:, 0] = np.array(seen)[top].ravel(); r[:, 5] *= np.take_along_axis(n, top, 1).ravel(); hit = f[ok].copy(); hit[:, 0] = g[e[ok].argmax(1), 0] if len(g) else 0; w = np.repeat(ok, 3); told.append(np.r_[hit, r[~w]]); once.append(r[w])   # told: right names on boxes that hit an object; once: boxes on background removed
    sets.update(true_names=told, no_background_boxes=once); h = np.concatenate([np.array(iou(f[:, 1:5].astype(float), g[:, 1:]).max(0)) if len(f) else np.zeros(len(g)) for f, g in zip(found, truth) if len(g)]); y = np.concatenate([g[:, 0] for g in truth])
    ok_ = np.array(seen)[pt.argmax(1)] == y; wrong = {}; [wrong.__setitem__((a, b), wrong.get((a, b), 0) + 1) for a, b in zip(y.astype(int), np.array(seen)[pt.argmax(1)]) if a != b]
    clip = lambda p: os.path.basename(p).split('__color_')[-1].rsplit('_', 1)[0]; cl = np.array([clip(p) for (p, _), g in zip(d.test, truth) for _ in g]); trained = {clip(p) for t in range(T) for p, _ in d.task_images(t)[0]}
    if os.environ.get('CLIPS'):
        print('test clips', len(set(cl)), 'of which also in training', len(set(cl) & trained)); print('per clip right %:', sorted([(round(100 * ok_[cl == c].mean()), int((cl == c).sum()), c) for c in set(cl)]))
        print('most common mix-ups:', [(d.classes[a], d.classes[b], n, int((y == a).sum())) for (a, b), n in sorted(wrong.items(), key=lambda v: -v[1])[:22]]); print('same tool family among the wrong ones %.0f %%' % (100 * sum(n for (a, b), n in wrong.items() if d.classes[a].split('_')[0].split()[0] == d.classes[b].split('_')[0].split()[0]) / sum(wrong.values())))
        top3 = np.array(seen)[np.argsort(-pt, 1)[:, :3]]; print('right name in the top 3: %.1f %%' % (100 * (top3 == y[:, None]).any(1).mean()))
    print(f'objects found at IoU .5: {100 * (h >= .5).mean():.1f} %; names of true boxes right {100 * (np.array(seen)[pt.argmax(1)] == y).mean():.1f} %', flush=True); np.savez_compressed(os.environ['OUT'], p=p.astype(np.float32), n=[len(f) for f in found], found=np.concatenate(found))
    with ProcessPoolExecutor(4) as ex:
        for n, r in ex.map(job, sets.items()): print(f'{n:20s} mAP50 {r["mAP50"]:.1f}  {[v if v is None else round(v) for v in r["mAP50_by_task"]]}', flush=True)
