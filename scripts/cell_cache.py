"""The 7 x 7 backbone cells of boxes (yolo/cone_native.py LAYERS), cached:
python scripts/cell_cache.py <run dir> <out file> <detector task> <images per task> <seed> <views: plain,flip,...sizes like 800 or f512> <task> [<task> ...]   env PART=train|val, PREV=1: also seen by the previous detector"""
import sys, os, re, time, numpy as np, torch, torchvision
sys.path.insert(0, '.')
from ultralytics import YOLO
from yolo.cone_native import LAYERS, Boxes
from yolo.data import DataManager

@torch.no_grad()
def cells(nets, items, views):
    """items [(path, (n, 4) relative boxes)] -> per view, per net (boxes, 512, 7, 7) in the order of the items"""
    out = []
    for v in views:
        turn = int(v[1]) if v[0] == 'r' else 0; v = v[2:] if turn else v; flip, size = v.startswith('f'), int(v.lstrip('f') or 640); load = torch.utils.data.DataLoader(Boxes(items, size), 16, num_workers=6, collate_fn=lambda v: v); o = [[] for _ in nets]
        store = {}; hooks = [net.model[i].register_forward_hook(lambda _, a, q, n=n, i=i: store.__setitem__((n, i), q)) for n, net in enumerate(nets) for i in LAYERS]
        for part in load:
            got = [[None] * len(part) for _ in nets]
            for s in {tuple(x.shape) for x, _ in part}:
                g = [i for i, (x, _) in enumerate(part) if tuple(x.shape) == s]; x = torch.stack([part[i][0] for i in g]).cuda(); W = x.shape[3]
                rois = [part[i][1].float().cuda() for i in g]; counts = [len(r) for r in rois]
                if flip: x = x.flip(3); rois = [torch.stack([W - r[:, 2], r[:, 1], W - r[:, 0], r[:, 3]], 1) for r in rois]
                for _ in range(turn):                             # quarter turns
                    W = x.shape[3]; x = x.rot90(1, (2, 3)); rois = [torch.stack([r[:, 1], W - r[:, 2], r[:, 3], W - r[:, 0]], 1) for r in rois]
                W = x.shape[3]
                for n, net in enumerate(nets):
                    net(x); f = torch.cat([torchvision.ops.roi_align(store[n, i].float(), rois, 7, store[n, i].shape[3] / W, 2, True) for i in LAYERS], 1).half().cpu()
                    for i, q in zip(g, f.split(counts)): got[n][i] = q
            for n in range(len(nets)): o[n] += got[n]
        [h.remove() for h in hooks]; out.append([torch.cat(q) for q in o])
    return out

def some(items, n, seed): items = [x for x in items if x[1]]; return [items[i] for i in np.sort(np.random.default_rng(seed).permutation(len(items))[:n])]
PROTOCOL = os.environ.get('PROTOCOL', 'gc6d_inc10,gc6d,inc10').split(',')                           # folder, dataset, split
data = lambda: DataManager(dict(data_path=f'data/yolo_protocols/{PROTOCOL[0]}', dataset=PROTOCOL[1], split=PROTOCOL[2]))
scene_of = lambda p: int(re.search(r'color_(\d+)_', os.path.basename(p)).group(1)) if PROTOCOL[1] == 'gc6d' else LATE.get(p, 0)
LATE = {}
def mark_late(items, share=.25):
    """clips: the last quarter of the training frames of every clip is 'scene' 1, a stand-in for a test on later frames"""
    clips = {}
    for p, _ in items: clips.setdefault(re.sub(r'_\d+\.\w+$', '', os.path.basename(p)), []).append(p)
    for v in clips.values(): v.sort(key=lambda p: int(re.search(r'_(\d+)\.\w+$', p).group(1))); LATE.update({p: 1 for p in v[len(v) - round(share * len(v)):]})
if __name__ == '__main__':
    run, dest, T, n, seed, views, tasks = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6].replace('plain', '640').replace('flip', 'f640').split(','), [int(v) - 1 for v in sys.argv[7:]]; c = time.time()
    d = data(); part = int(os.environ.get('PART', 'train') == 'val')
    if PROTOCOL[1] == 'instrument28': [mark_late(d.task_images(t)[0]) for t in tasks]
    items = sum([some(d.task_images(t)[part], n, seed + t) for t in tasks], []); task = [t for t in tasks for x in some(d.task_images(t)[part], n, seed + t) for _ in x[1]]
    nets = [YOLO(f'{run}/runs/task{t}/weights/last.pt').model.float().cuda().eval() for t in [T] + [T - 1] * (T > 1 and bool(os.environ.get('PREV')))]
    out = cells(nets, [(p, np.array([v[1:] for v in b])) for p, b in items], views); os.makedirs(os.path.dirname(dest), exist_ok=True)
    torch.save(dict(cells=[torch.cat([v[k] for v in out]) for k in range(len(nets))], views=len(views), y=torch.tensor([v[0] for _, b in items for v in b]), scene=torch.tensor([scene_of(p) for p, b in items for _ in b]), task=torch.tensor(task)), dest)
    print(dest, len(task), 'boxes', round(os.path.getsize(dest) / 2**30, 1), 'GB', round(time.time() - c), 's')
