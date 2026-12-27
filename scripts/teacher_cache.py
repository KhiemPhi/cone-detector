"""The teacher's feature of every labelled box of a protocol, kept on disk: {image name: (k, D) in the order of its label rows}.

    python scripts/teacher_cache.py <device> <protocol dir> <out file> [timm model@size]
"""
import os
import sys

import timm
import torch

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from teacher_probe import features          # noqa: E402
from yolo.crop_memory import CropMemory     # noqa: E402
from yolo.data import _folder               # noqa: E402

device, root, out = f'cuda:{sys.argv[1]}', sys.argv[2], sys.argv[3]
model, _, size = (sys.argv[4] if len(sys.argv) > 4 else 'vit_large_patch14_dinov2.lvd142m@448').partition('@')
net = timm.create_model(model, pretrained=True, num_classes=0, img_size=int(size)).to(device).eval()
cfg, table, parts = net.pretrained_cfg, {}, {}
for part in ('train', 'test'):
    items = [x for x in _folder(root, part) if x[1]]
    f, y = features(net, items, int(size), cfg['mean'], cfg['std'], device)
    f = torch.nn.functional.normalize(f, dim=1)
    parts[part], at = (f, y), 0
    for path, boxes in items:
        table[os.path.basename(path)] = f[at:at + len(boxes)].float()
        at += len(boxes)
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.save(table, out)
memory = CropMemory(f.shape[1], 8)
memory.write(*parts['train'])
p = memory.probabilities(parts['test'][0], sorted(memory.means))['fused']
print(f'{len(table)} images; the teacher names {100 * (p.argmax(1) == parts["test"][1]).mean():.1f} % of the boxes of the held-out streams', flush=True)
torch.save(dict(p=p, y=parts['test'][1], names=[os.path.basename(x[0]) for x in _folder(root, 'test') if x[1] for _ in x[1]]), out.replace('.pt', '_test_naming.pt'))
