"""Would a second look at each box help the naming? The box is cut out, resized and passed through the detector's own backbone again
(no second network); its feature is [mean | max] over the whole map of layers 4, 6 and 8, as for the box features.
Yardstick, not the method: the last detector of a run, cones written from labelled training boxes of all classes seen (up to 150 a
class), labelled test boxes named. Compares: box features of the run / second look at 224 and 320 pixels / both together.
python scripts/crop_pass_test.py <device> <run dir>"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from yolo import cone_native as cn
from yolo.data import DataManager

run = sys.argv[2]
args = json.load(open(run + '/results.json'))['settings']
data = DataManager(args)
T = max(t for t in range(data.nb_tasks) if os.path.exists(f'{run}/memory_task{t + 1}.pt'))
seen, net = data.seen(T), YOLO(f'{run}/runs/task{T + 1}/weights/last.pt').model.float().cuda().eval()
rng = np.random.default_rng(0)


class Crops(torch.utils.data.Dataset):
    def __init__(self, rows, size):
        self.rows, self.size = rows, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        path, (x1, y1, x2, y2) = self.rows[i]
        with Image.open(path) as im:
            im = im.convert('RGB')
        W, H = im.size
        w, h = x2 - x1, y2 - y1
        side = max(w * W, h * H) * 1.1                             # a square around the box: the object keeps its shape
        cx, cy = (x1 + x2) / 2 * W, (y1 + y2) / 2 * H
        crop = im.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))).resize((self.size, self.size))
        return torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255


@torch.no_grad()
def second_look(rows, size):
    store, out = {}, []
    hooks = [net.model[i].register_forward_hook(lambda _, a, o, i=i: store.__setitem__(i, o)) for i in cn.LAYERS]
    for x in torch.utils.data.DataLoader(Crops(rows, size), 64, num_workers=6):
        x = x.cuda()
        y = x
        for i, layer in enumerate(net.model[:cn.LAYERS[-1] + 1]):  # the backbone only
            y = layer(y)
        out.append(torch.cat([torch.cat([store[i].mean((2, 3)), store[i].amax((2, 3))], 1) for i in cn.LAYERS], 1).cpu())
    [h.remove() for h in hooks]
    return torch.cat(out)


def rows_of(items, per_class=None):
    rows = [(p, tuple(b[1:]), b[0]) for p, boxes in items for b in boxes if b[0] in seen]
    if per_class:
        keep = []
        for c in seen:
            k = [i for i, r in enumerate(rows) if r[2] == c]
            keep += sorted(rng.choice(k, min(per_class, len(k)), replace=False).tolist()) if k else []
        rows = [rows[i] for i in keep]
    return rows

train = rows_of([x for t in range(T + 1) for x in data.task_images(t)[0]], 150)
test = rows_of(data.test)
ytr, yte = np.array([r[2] for r in train]), np.array([r[2] for r in test])
roi = lambda rows: torch.cat([cn.box_features([net], [(p, np.array([b]))], args['image_size'], workers=0)[0] for p, b, _ in rows]) if False else cn.box_features([net], [(p, np.array([b])) for p, b, _ in rows], args['image_size'])[0]
feats = {'box features of the run': (roi(train), roi(test))}
for size in (224, 320):
    feats[f'second look, {size} px'] = (second_look([r[:2] for r in train], size), second_look([r[:2] for r in test], size))
feats['box features + second look 320'] = tuple(torch.cat([feats['box features of the run'][i], feats['second look, 320 px'][i]], 1) for i in range(2))
print(f'{run}: after task {T + 1}, {len(seen)} classes, {len(train)} training boxes, {len(test)} test boxes')
for name, (a, b) in feats.items():
    m = cn.ConeMemory()
    m.write(a, ytr)
    pred = np.array(seen)[m.probabilities(b, seen)['fused'].argmax(1)]
    own = []
    for t in range(T + 1):
        k = np.isin(yte, data.tasks[t])
        if k.any():
            cols = [seen.index(c) for c in data.tasks[t]]
            own.append((np.array(data.tasks[t])[m.probabilities(b[torch.from_numpy(k)], seen)['fused'][:, cols].argmax(1)] == yte[k]).mean())
    print(f'  {name:34s} named right among all classes {100 * np.mean([(pred == yte)[yte == c].mean() for c in seen if (yte == c).any()]):.1f} %;  within their own task {100 * np.mean(own):.1f} %', flush=True)
