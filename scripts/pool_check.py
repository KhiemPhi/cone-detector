"""GC6D: how much better are true boxes named if the box feature reads only the object? No training; cones are written afresh for every pooling.
    CUDA_VISIBLE_DEVICES=1 python scripts/pool_check.py <run dir> [test images] [train images]
whole = as now; mask = cells of the visible part (dataset masks: an upper limit, not usable by the method); centre = gaussian around the middle;
shared = a cell counts 1 / (1 + number of other boxes over it); '+' = whole and the other one side by side."""
import json, os, sys, cv2, numpy as np, torch, torchvision
sys.path.insert(0, '.')
from functools import lru_cache
from ultralytics import YOLO
from yolo.cone_native import ConeMemory, LAYERS
from yolo.data import DataManager, run_and_frame
from yolo.detector import letterbox
SCENES, G = os.path.expanduser('~/research/datasets/graspclutter6d/scenes'), 7
run = sys.argv[1]; nt, nr = (int(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (350, 1500)
d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); T = d.nb_tasks; g = np.random.default_rng(0)
pick = lambda x, n: [x[i] for i in g.permutation(len(x))[:n]]

@lru_cache(4)
def info(scene):
    return json.load(open(f'{SCENES}/{scene}/scene_gt_info.json'))

class Frames(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        torch.set_num_threads(1); cv2.setNumThreads(1)
        path, boxes = self.items[i]
        x, (w, h, px, py) = letterbox(path, 640)
        b = np.array([v[1:] for v in boxes], np.float32); y = np.array([v[0] for v in boxes])
        scene, frame = os.path.splitext(os.path.basename(path))[0].split('_')[-2:]
        gt = np.array([v['bbox_obj'] for v in info(scene)[str(int(frame))]], float); gt[:, 2:] += gt[:, :2]
        W = np.zeros((len(b), 3, G, G), np.float32); seen = np.zeros(len(b)); ok = np.zeros(len(b), bool)
        c = (np.arange(G) + .5) / G; cy, cx = np.meshgrid(c, c, indexing='ij')
        for j, q in enumerate(b):
            e = np.abs(gt - q * np.array([1920, 1080, 1920, 1080])).max(1); k = int(e.argmin())
            X, Y = q[0] + cx * (q[2] - q[0]), q[1] + cy * (q[3] - q[1])
            o = np.delete(b, j, 0)
            n = ((X[..., None] > o[:, 0]) & (X[..., None] < o[:, 2]) & (Y[..., None] > o[:, 1]) & (Y[..., None] < o[:, 3])).sum(-1)
            W[j, 1] = np.exp(-((cx - .5) ** 2 + (cy - .5) ** 2) / (2 * .2 ** 2)); W[j, 2] = 1 / (1 + n)
            if e[k] < 4:
                m = cv2.imread(f'{SCENES}/{scene}/mask_visib/{int(frame):06d}_{k:06d}.png', 0)
                x1, y1, x2, y2 = [int(round(v)) for v in q * np.array([1920, 1080, 1920, 1080])]
                p = m[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
                if p.size and p.any():
                    W[j, 0] = cv2.resize((p > 0).astype(np.float32), (G, G), interpolation=cv2.INTER_AREA); seen[j] = (p > 0).mean(); ok[j] = True
        return x, torch.tensor(b) * torch.tensor([w, h, w, h]) + torch.tensor([px, py, px, py]), y, torch.tensor(W), seen, ok

net = YOLO(f'{run}/runs/task{T}/weights/last.pt').model.float().cuda().eval()
store = {}
for i in LAYERS: net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o))

@torch.no_grad()
def read(items):
    out, Y, S, O = {k: [] for k in ('whole', 'mask', 'centre', 'shared')}, [], [], []
    for x, b, y, w, s, ok in torch.utils.data.DataLoader(Frames(items), 1, num_workers=7, collate_fn=lambda v: v[0]):
        net(x[None].cuda()); b, w = b.float().cuda(), w.cuda(); f = {k: [] for k in out}
        for i in LAYERS:
            r = torchvision.ops.roi_align(store[i].float(), [b], G, store[i].shape[3] / 640, 2, True)
            f['whole'].append(torch.cat([r.mean((2, 3)), r.amax((2, 3))], 1))
            for n, k in enumerate(('mask', 'centre', 'shared')):
                v = w[:, n:n + 1]; top = v.amax((2, 3), keepdim=True).clamp(min=1e-6)
                f[k].append(torch.cat([(r * v).sum((2, 3)) / v.sum((2, 3)).clamp(min=1e-6), r.masked_fill(v < .5 * top, -1e4).amax((2, 3))], 1))
        for k in out: out[k].append(torch.cat(f[k], 1).cpu())
        Y.append(y); S.append(s); O.append(ok)
    out = {k: torch.cat(v) for k, v in out.items()}
    for k in ('mask', 'centre', 'shared'): out['whole+' + k] = torch.cat([out['whole'], out[k]], 1)
    return out, np.concatenate(Y), np.concatenate(S), np.concatenate(O)

te = read(pick([x for x in d.test if x[1]], nt)); tr = read([x for t in range(T) for x in pick([x for x in d.task_images(t)[0] if x[1]], nr // T)])
print(f'masks matched: test {100*te[3].mean():.0f} %, train {100*tr[3].mean():.0f} %')
for k in te[0]:
    a, b = tr[3], te[3]                                     # every pooling on the same boxes: those with a mask
    m = ConeMemory(); m.write(tr[0][k][a], tr[1][a]); cl = sorted(m.means); y = te[1][b]; s = te[2][b]
    ok = np.array(cl)[m.probabilities(te[0][k][b], cl)['fused'].argmax(1)] == y
    print(f'{k:13s} right {100*ok.mean():.1f} %   by visible share of the box: ' + '  '.join(f'{int(100*l)}-{int(100*h)} %: {100*ok[(s >= l) & (s < h)].mean():.0f} ({((s >= l) & (s < h)).sum()})' for l, h in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01))), flush=True)
