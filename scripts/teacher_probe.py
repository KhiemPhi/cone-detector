"""Which frozen encoder names the surgery test boxes best from crops? (the ceiling a distilled student aims at)

    python scripts/teacher_probe.py <device> <timm model>[@size] ...

Cones from the features of all training boxes, the ground-truth test boxes named among all classes.
"""
import sys

import numpy as np
import timm
import torch
from PIL import Image

sys.path.insert(0, '.')
from yolo.crop_memory import CropMemory   # noqa: E402
from yolo.data import DataManager         # noqa: E402


@torch.no_grad()
def features(net, items, size, mean, std, device, padding=.1):
    out, batch, labels = [], [], []
    mean, std = torch.tensor(mean).view(1, 3, 1, 1).to(device), torch.tensor(std).view(1, 3, 1, 1).to(device)

    def flush():
        if batch:
            with torch.autocast('cuda', dtype=torch.float16):
                f = net((torch.stack(batch).to(device) - mean) / std)
            out.append(f.double().cpu())
            batch.clear()
    for path, boxes in items:
        if not len(boxes):
            continue
        with Image.open(path) as im:
            im = im.convert('RGB')
        W, H = im.size
        for c, x1, y1, x2, y2 in boxes:
            dx, dy = padding * (x2 - x1), padding * (y2 - y1)
            x1, y1, x2, y2 = max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + dy)
            left, top = int(x1 * W), int(y1 * H)
            crop = im.crop((left, top, max(int(x2 * W), left + 2), max(int(y2 * H), top + 2))).resize((size, size), Image.BICUBIC)
            batch.append(torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255)
            labels.append(int(c))
            if len(batch) == 32:
                flush()
    flush()
    return torch.cat(out), np.array(labels)


def main(device, names):
    device = f'cuda:{device}'
    data = DataManager(dict(data_path='data/yolo_protocols/instrument28_inc7_timesplit', dataset='instrument28', split='inc7'))
    train = [x for t in range(data.nb_tasks) for x in data.task_images(t)[0]]
    held = [x for t in range(data.nb_tasks) for x in data.task_images(t)[1]]
    classes = list(range(len(data.classes)))
    for name in names:
        name, _, size = name.partition('@')
        try:
            net = timm.create_model(name, pretrained=True, num_classes=0, **(dict(img_size=int(size)) if size and 'hiera' not in name else {})).to(device).eval()
            cfg = net.pretrained_cfg
            size = int(size) if size else cfg['input_size'][-1]
            x, y = features(net, train, size, cfg['mean'], cfg['std'], device)
            memory = CropMemory(x.shape[1], 8)
            memory.write(x, y)
            line = f'{name} @{size} dim {x.shape[1]} params {sum(p.numel() for p in net.parameters()) / 1e6:.0f}M:'
            for label, items in (('held-out', held), ('test', data.test)):
                q, y = features(net, items, size, cfg['mean'], cfg['std'], device)
                p = memory.probabilities(q, classes)['fused']
                line += f' {label} {100 * (p.argmax(1) == y).mean():.1f}'
            print(line, flush=True)
            del net
            torch.cuda.empty_cache()
        except Exception as e:   # a gated or missing model must not stop the rest
            print(name, 'failed:', repr(e)[:200], flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2:])
