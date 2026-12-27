"""Surgery: does leaving the hand out of the box feature, and adding the tip, help naming? Cones from labelled training boxes (60 a class),
labelled test boxes named among all 28 classes. Hand masks: scripts/hand_masks.py (no hand label).
  plain        the box feature as the detector has it (7 x 7 cells of layers 4, 6, 8; mean and max)
  no hand      the same without the cells on the hand
  + tip        ... joined with the feature of the tip window (yolo.clutter.tip_windows), read from the SAME maps
  + tip, look  ... joined with the feature of the tip window enlarged to 320 x 320 and passed through the backbone again
python scripts/hand_tip_probe.py <device> <name>=<file> ..."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn.functional as F
from torchvision.ops import roi_align
from yolo import cone_native as cn
from yolo.clutter import Objects, free_features, tip_windows
from yolo.cone_ssl import backbone, box_features
from yolo.data import DataManager
from scripts.robust_probe_load import load
data = DataManager(dict(data_path='data/yolo_protocols/instrument28_inc7_timesplit', dataset='instrument28', split='inc7'))
hands = {**dict(np.load('data/hand_masks/instrument28_timesplit.npz')), **dict(np.load('data/hand_masks/instrument28_timesplit_test.npz'))}


def rows(items, per_class, rng):
    r = [(p, tuple(b[1:]), b[0]) for p, boxes in items for b in boxes]
    keep = []
    for c in sorted({x[2] for x in r}):
        k = [i for i, x in enumerate(r) if x[2] == c]
        keep += sorted(rng.choice(k, min(per_class, len(k)), replace=False).tolist())
    return [r[i] for i in keep]


class Masked(Objects):
    def __getitem__(self, i):
        m = hands.get(os.path.basename(self.rows[i][0]))
        return (*super().__getitem__(i), torch.zeros(1, 160, 160) if m is None else torch.from_numpy(m)[None].float(), m is not None)


@torch.no_grad()
def feats(m, r):
    out, gen = {k: [] for k in ('plain', 'no hand', '+ tip', '+ tip, look')}, torch.Generator().manual_seed(0)
    for x, b, h, ok in torch.utils.data.DataLoader(Masked([v[:2] for v in r], 640), 32, num_workers=6):
        x, b, h = x.cuda(), b.cuda(), h.cuda()
        n = torch.arange(len(b), device='cuda')[:, None].float()
        maps, w = backbone(m, x), tip_windows(b, h, ok, gen)
        plain, free = box_features(maps, torch.cat([n, b], 1), 640).float(), free_features(maps, torch.cat([n, b], 1), 640, F.interpolate(h, size=640)).float()
        tip = box_features(maps, torch.cat([n, w], 1), 640).float()
        look = box_features(backbone(m, roi_align(x, torch.cat([n, w], 1), 320, 1., 2, True)), torch.cat([n, torch.tensor([[0., 0., 320., 320.]], device='cuda').repeat(len(b), 1)], 1), 320).float()
        for k, v in (('plain', plain), ('no hand', free), ('+ tip', torch.cat([free, tip], 1)), ('+ tip, look', torch.cat([free, look], 1))):
            out[k].append(v.cpu())
    return {k: torch.cat(v) for k, v in out.items()}

rng = np.random.default_rng(0)
tr, te = rows([x for t in range(data.nb_tasks) for x in data.task_images(t)[0]], 60, rng), rows(data.test, 40, rng)
print('hand mask on %.0f %% of the training boxes, %.0f %% of the test boxes' % (100 * np.mean([os.path.basename(v[0]) in hands for v in tr]), 100 * np.mean([os.path.basename(v[0]) in hands for v in te])))
ytr, yte = np.array([v[2] for v in tr]), np.array([v[2] for v in te])
classes = sorted(set(ytr.tolist()))
print(f"{'':28s}" + ''.join(f'{k:>14s}' for k in ('plain', 'no hand', '+ tip', '+ tip, look')), flush=True)
for arg in sys.argv[2:]:
    name, file = arg.split('=')
    m = load(file)
    ftr, fte, line = feats(m, tr), feats(m, te), f'{name:28s}'
    for k in ftr:
        mem = cn.ConeMemory()
        mem.write(ftr[k], ytr)
        pr = np.array(classes)[mem.probabilities(fte[k], classes)['fused'].argmax(1)]
        line += '%14.1f' % (100 * float(np.mean([(pr == yte)[yte == c].mean() for c in classes if (yte == c).any()])))
    print(line, flush=True)
