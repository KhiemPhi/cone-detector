"""How strong are the box features of a backbone before any detector training? CPU.
python scripts/ssl_probe.py <name>=<file> ...     file: yolo26n-cls.pt, a state dict of yolo/cone_ssl.py, or a detector checkpoint
Cones are written from labelled training boxes of ALL 50 classes of CORe50 and test boxes are named among all 50 (mean per class),
and among the classes of the box's own task."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
torch.set_num_threads(12)
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from yolo import cone_native as cn
from yolo.cone_ssl import backbone, box_features
from yolo.data import DataManager
data, rng = DataManager(dict(data_path='data/yolo_protocols/core50_inc10', dataset='core50', split='inc10')), np.random.default_rng(0)

def pick(items, n):
    items = [x for x in items if x[1]]
    items = [items[i] for i in sorted(rng.choice(len(items), min(n, len(items)), replace=False))]
    return [(p, np.array([b[1:] for b in bx])) for p, bx in items], np.array([b[0] for _, bx in items for b in bx])

def load(file):
    if file.endswith('-cls.pt') or 'ssl' in file:
        m = DetectionModel('yolo26n.yaml', nc=1, verbose=False)
        w = torch.load(file, map_location='cpu', weights_only=False)
        m.load(w) if file.endswith('-cls.pt') else m.load_state_dict(w['model'])
        return m.eval()
    return YOLO(file).model.float().eval()

@torch.no_grad()
def feats(m, items):
    out = []
    for x, b in torch.utils.data.DataLoader(cn.Boxes(items, 640), 1, num_workers=6, collate_fn=lambda v: v[0]):
        out.append(box_features(backbone(m, x[None]), torch.cat([torch.zeros(len(b), 1), b], 1), x.shape[2]))
    return torch.cat(out)

train = [pick(data.task_images(t)[0], 250) for t in range(data.nb_tasks)]
test, ytest = pick(data.test, 900)
every = sorted(set(c for t in data.tasks for c in t))
for arg in sys.argv[1:]:
    name, file = arg.split('=')
    m, mem = load(file), cn.ConeMemory()
    for it, y in train:
        mem.write(feats(m, it), y)
    f = feats(m, test)
    acc = lambda p: round(100 * float(np.mean([(p == ytest)[ytest == c].mean() for c in every if (ytest == c).any()])), 1)
    p = np.array(every)[mem.probabilities(f, every)['fused'].argmax(1)]
    own = np.zeros_like(ytest)
    for cl in data.tasks:
        k = np.isin(ytest, cl)
        if k.any():
            own[k] = np.array(cl)[mem.probabilities(f[k], cl)['fused'].argmax(1)]
    print(f'{name:28s} all 50 classes {acc(p)}   own task only {acc(own)}', flush=True)
