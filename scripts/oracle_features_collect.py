"""Features of every layer of the oracle (YOLO26n trained on hand + CORe50 + GC6D at once) and of the detectors after each task of the
stream hand -> CORe50 -> GC6D, on the same image positions.    python scripts/oracle_features_collect.py [gpu]

grams  per model, layer, dataset, part (train/test) and region (object: inside labelled boxes, any: whole image): the sums needed for
       similarity (linear CKA) and for least-squares maps from a model's layer to the same layer of the oracle
rois   mean of a 7 x 7 RoIAlign of every layer at labelled boxes, with class, dataset and part
"""
import os
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(.2)
from yolo.data import DataManager
from yolo.detector import letterbox

B = 'logs/yolo26n/sequence/'
RUN = {'oracle': B + 'joint/joint_lr002/seed0/runs/task1/weights/last.pt',
       **{f'finetune{t}': B + f'hand-core50-gc6d/finetune_lr002/seed0/runs/task{t}/weights/last.pt' for t in (1, 2, 3)},
       **{f'ours{t}': B + f'hand-core50-gc6d/crop_classifier/seed0/runs/task{t}/weights/last.pt' for t in (1, 2, 3)}}
SETS, N = ['hand', 'core50', 'gc6d'], dict(train=dict(hand=735, core50=1000, gc6d=900), test=dict(hand=300, core50=300, gc6d=300))
POSITIONS, BOXES = 128, 8


def sample(data):
    """{(dataset, part): items} with a fixed seed"""
    rng, out = np.random.default_rng(0), {}
    train = sum((data.task_images(t)[0] for t in range(data.nb_tasks)), [])
    for part, items in (('train', train), ('test', data.test)):
        for d in SETS:
            v = [x for x in items if f'__color_{d}_' in x[0] and x[1]]
            out[d, part] = [v[i] for i in sorted(rng.choice(len(v), min(N[part][d], len(v)), replace=False))]
    return out


class Load(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        x, (w, h, px, py) = letterbox(self.items[i][0], 640)
        boxes = self.items[i][1]
        if len(boxes) > BOXES:
            boxes = [boxes[j] for j in np.random.default_rng(i).choice(len(boxes), BOXES, replace=False)]
        b = torch.tensor([b[1:] for b in boxes]).float() * torch.tensor([w, h, w, h]) + torch.tensor([px, py, px, py])
        return x, b, torch.tensor([int(b[0]) for b in boxes])


def network(name):
    if name == 'imagenet':
        return YOLO('yolo26n.yaml').load('yolo26n-cls.pt').model.float().cuda().eval()
    return YOLO(RUN[name]).model.float().cuda().eval()


def main():
    data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
    names = ['oracle', 'imagenet'] + [k for k in RUN if k != 'oracle']
    nets = {k: network(k) for k in names}
    kinds = [type(m).__name__ for m in nets['oracle'].model]
    layers = [i for i, k in enumerate(kinds) if k not in ('Concat', 'Upsample', 'Detect')]
    print(list(enumerate(kinds)), flush=True)
    store = {}
    for k, net in nets.items():
        for i in layers:
            net.model[i].register_forward_hook(lambda _, a, o, k=k, i=i: store.__setitem__((k, i), o))
    grams, rois, rng, start = {}, {(k, i): [] for k in names for i in layers}, torch.Generator(device='cuda').manual_seed(0), time.time()
    label, origin = [], []
    for (d, part), items in sample(data).items():
        for x, b, c in torch.utils.data.DataLoader(Load(items), 1, num_workers=4, collate_fn=lambda v: v[0]):
            x, b = x[None].cuda(), b.cuda()
            H, W = x.shape[2:]
            with torch.no_grad():
                for net in nets.values():
                    net(x)
                # the same relative points in every layer: half inside a random box, half anywhere
                u = torch.rand(2 * POSITIONS, 2, generator=rng, device='cuda')
                j = torch.randint(len(b), (POSITIONS,), generator=rng, device='cuda')
                inside = b[j, :2] + u[:POSITIONS] * (b[j, 2:] - b[j, :2])
                points = torch.cat([inside, u[POSITIONS:] * torch.tensor([W, H], device='cuda')])
                for i in layers:
                    h, w = store['oracle', i].shape[2:]
                    col, row = (points[:, 0] * w / W).long().clamp(0, w - 1), (points[:, 1] * h / H).long().clamp(0, h - 1)
                    f = {k: store[k, i][0][:, row, col].T.double() for k in names}
                    for r, s in (('object', slice(0, POSITIONS)), ('any', slice(POSITIONS, None))):
                        y = f['oracle'][s]
                        for k in names:
                            v = f[k][s]
                            g = grams.setdefault((k, i, d, part, r), None)
                            new = [len(v), v.sum(0), v.T @ v, v.T @ y]
                            grams[k, i, d, part, r] = new if g is None else [p + q for p, q in zip(g, new)]
                    for k in names:
                        rois[k, i].append(torchvision.ops.roi_align(store[k, i].float(), [b], 7, w / W, 2, True).mean((2, 3)).half().cpu())
            label.append(c)
            origin += [(d, part)] * len(c)
        print(d, part, len(items), f'{(time.time() - start) / 60:.1f} min', flush=True)
    torch.save(dict(grams={k: [v[0]] + [z.cpu() for z in v[1:]] for k, v in grams.items()}, rois={k: torch.cat(v) for k, v in rois.items()},
                    label=torch.cat(label), origin=origin, names=names, layers=layers, kinds=kinds, classes=data.classes), 'logs/oracle_features/features.pt')


if __name__ == '__main__':
    main()
