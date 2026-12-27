"""How well do the box features of a backbone name objects, clean and in clutter? Cones are written from labelled training boxes of all
classes (up to 60 a class, clean images); labelled test boxes are named among all classes
  clean     the test image as it is
  clutter   up to 3 pieces of other test objects pasted against and partly over the object (yolo/clutter.compose, fixed seed)
  alike     share of the clean errors... reported as: named right among the 5 nearest classes of the true one (look-alikes only)
python scripts/robust_probe.py <device> <name>=<file> ...      file: yolo26n-cls.pt, a state dict of yolo/clutter.py, or a detector"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from yolo import cone_native as cn
from yolo.clutter import Objects, compose
from yolo.cone_ssl import backbone, box_features
from yolo.data import DataManager
SETS = [('core50', 'data/yolo_protocols/core50_inc10', 'inc10'), ('surgery', 'data/yolo_protocols/instrument28_inc7_timesplit', 'inc7'),
        ('robot', 'data/yolo_protocols/lab_inc7', 'inc7'), ('gc6d', 'data/yolo_protocols/gc6d_inc10', 'inc10')]
NAME = dict(core50='core50', surgery='instrument28', robot='lab', gc6d='gc6d')


def load(file):
    if file.endswith('-cls.pt') or '/ssl/' in file:
        m = DetectionModel('yolo26n.yaml', nc=1, verbose=False)
        w = torch.load(file, map_location='cpu', weights_only=False)
        m.load(w) if file.endswith('-cls.pt') else m.load_state_dict(w['model'])
        return m.cuda().eval()
    return YOLO(file).model.float().cuda().eval()


def rows(items, per_class, rng):
    r = [(p, tuple(b[1:]), b[0]) for p, boxes in items for b in boxes]
    keep = []
    for c in sorted({x[2] for x in r}):
        k = [i for i, x in enumerate(r) if x[2] == c]
        keep += sorted(rng.choice(k, min(per_class, len(k)), replace=False).tolist())
    return [r[i] for i in keep]


@torch.no_grad()
def feats(m, r, clutter):
    out, gen = [], torch.Generator().manual_seed(0)
    for x, b in torch.utils.data.DataLoader(Objects([v[:2] for v in r], 640), 32, num_workers=6, shuffle=False):
        if clutter:
            x, b = compose(x, b, gen, 3, move=0.)
        x, b = x.cuda(), b.cuda()
        out.append(box_features(backbone(m, x), torch.cat([torch.arange(len(b), device='cuda')[:, None].float(), b], 1), 640).float().cpu())
    return torch.cat(out)

sets = {}
for name, path, split in SETS:
    data, rng = DataManager(dict(data_path=path, dataset=NAME[name], split=split)), np.random.default_rng(0)
    te = rows(data.test, 20, rng)
    order = rng.permutation(len(te)).tolist()                     # mixed order: the pieces pasted in a batch come from other classes
    sets[name] = (rows([x for t in range(data.nb_tasks) for x in data.task_images(t)[0]], 60, rng), [te[i] for i in order])
print(f"{'':34s}" + ''.join(f'{n + " clean":>15s}{n + " clutter":>17s}{n + " alike":>15s}' for n in sets), flush=True)
for arg in sys.argv[2:]:
    name, file = arg.split('=')
    m, line = load(file), f'{name:34s}'
    for n, (tr, te) in sets.items():
        ytr, yte = np.array([v[2] for v in tr]), np.array([v[2] for v in te])
        classes, mem = sorted(set(ytr.tolist())), cn.ConeMemory()
        mem.write(feats(m, tr, False), ytr)
        keep = np.isin(yte, classes)
        acc = lambda p: 100 * float(np.mean([(p == yte[keep])[yte[keep] == c].mean() for c in classes if (yte[keep] == c).any()]))
        means = torch.stack([mem.means[c] for c in classes]) / mem.spread()
        near = torch.cdist(means, means).argsort(1)[:, :5].numpy()               # every class with its 4 nearest classes
        res = []
        for clutter in (False, True):
            pr = mem.probabilities(feats(m, te, clutter)[torch.from_numpy(keep)], classes)['fused']
            res.append(acc(np.array(classes)[pr.argmax(1)]))
            if not clutter:
                idx = np.array([classes.index(c) for c in yte[keep]])
                sub = np.take_along_axis(pr, near[idx], 1)
                alike = acc(np.array(classes)[near[idx, sub.argmax(1)]])
        line += f'{res[0]:15.1f}{res[1]:17.1f}{alike:15.1f}'
    print(line, flush=True)
