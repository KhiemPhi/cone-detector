"""The real test set with the detector's own boxes: names by the stored cones of the run (as published), by the cell head's cones, and by both (geometric mean).
python scripts/cell_test.py <config> <run dir> <saved heads, comma separated> <task> [<task> ...]"""
import sys, os, json, numpy as np, torch, torchvision
sys.path[:0] = ['.', 'scripts']
from ultralytics import YOLO
from yolo import learners
from yolo.cone_native import LAYERS, Boxes, ConeMemory, ConeNative, name_boxes, predict
from yolo.data import DataManager
from yolo.protocol_scores import step_scores
from cell_probe import CellHead
from cell_stream import part, mean_max
import main_yolo
learners.Plain.score = lambda self, p: step_scores(p, self.data, self.t)
config, run, files, tasks = sys.argv[1], sys.argv[2], sys.argv[3].split(','), [int(v) for v in sys.argv[4:]]
s = dict(main_yolo.load_settings(['--config', config]), current_seed=0, log_dir=os.environ.get('OUT', '/tmp')); d = DataManager(s); saved = [torch.load(f, map_location='cpu', weights_only=False) for f in files]
def memory(state): m = ConeMemory(); m.__dict__.update(state); return m
for T in tasks:
    if os.environ.get('SPLIT') == 'val': d.test = [x for t in range(T) for x in d.task_images(t)[1]]; d.__dict__['ground_truth'] = [np.array(b, float).reshape(-1, 5) for _, b in d.test]
    L = ConeNative(dict(s), d); L.t = T - 1; model = YOLO(f'{run}/runs/task{T}/weights/last.pt'); old = memory(torch.load(f'{run}/memory_task{T}.pt', weights_only=False)); seen = [c for c in d.seen(T - 1) if c in old.means]
    found = predict(model, d.test, L.args); net = YOLO(f'{run}/runs/task{T}/weights/last.pt').model.float().cuda().eval(); heads = []
    for q in saved: a = q[T]['settings']; h = CellHead(a['kind'], a['dim']).cuda().eval(); h.load_state_dict(q[T]['net']); heads.append(h)
    store, F, out = {}, [], [[] for _ in heads]; [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in LAYERS]
    with torch.no_grad():
        for x, b in torch.utils.data.DataLoader(Boxes([(p, f[:, 1:5]) for (p, _), f in zip(d.test, found)], L.args['image_size']), 1, num_workers=6, collate_fn=lambda v: v[0]):
            if not len(b): continue
            net(x[None].cuda()); c = torch.cat([torchvision.ops.roi_align(store[i].float(), [b.float().cuda()], 7, store[i].shape[3] / x.shape[2], 2, True) for i in LAYERS], 1); F.append(torch.cat([mean_max(v) for v in c.split([store[i].shape[1] for i in LAYERS], 1)], 1).cpu())   # layer by layer, as the run stored it
            [o.append(h(c).cpu()) for h, o in zip(heads, out)]
    F = torch.cat(F).double(); pb = old.probabilities(F, seen)['fused']; score = lambda p: L.score(name_boxes(found, p, seen))
    def show(name, r): print(json.dumps(dict(task=T, name=name, mAP50=round(r['mAP50'], 2), by_task=[v if v is None else round(v, 1) for v in r['mAP50_by_task']])), flush=True)
    show('box average (old version)', score(pb))
    for f, q, o in zip(files, saved, out):
        m = memory(q[T]['memory']); D = q[T]['settings']['dim']; assert set(seen) <= set(m.means), 'classes missing'; ph = part(m, slice(0, D)).probabilities(torch.cat(o).double(), seen)['fused']; n = os.path.basename(f)
        g = np.sqrt(pb * ph); show(f'{n} both', score(g / g.sum(1, keepdims=True))); show(f'{n} head', score(ph))
