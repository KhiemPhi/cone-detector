"""Objects of an unlabelled picture folder with the teacher's target, for pre-training the student (scripts/distill_pretrain.py).

    python scripts/extra_objects.py <device> <picture folder> <basis file of scripts/teacher_table.py> <out file> [most pictures]

YOLOE finds the instruments by words and cuts them out; the teacher sees the same views as for our instruments (box, levelled
cut-out, its two ends; two pictures per levelled view instead of four) and its feature is put in the space of the basis.
Out: [(picture path, box x1 y1 x2 y2 relative, target (dim,))].
"""
import os, sys
import cv2, numpy as np, timm, torch, torch.nn.functional as F
from ultralytics import YOLOE
sys.path.insert(0, 'scripts')
from teacher_ceiling import views

WORDS = ['surgical instrument', 'scissors', 'forceps', 'tweezers', 'scalpel', 'syringe', 'clamp']
device, folder, basis, out = int(sys.argv[1]), sys.argv[2], torch.load(sys.argv[3]), sys.argv[4]
most = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
finder = YOLOE('weights/yoloe-11l-seg.pt')
finder.set_classes(WORDS, finder.get_text_pe(WORDS))
model, _, size = basis['model'].rpartition('_')
size = int(size)
net = timm.create_model(model, pretrained=True, num_classes=0, img_size=size).to(f'cuda:{device}').eval()
cfg = net.pretrained_cfg
mean, std = (torch.tensor(cfg[k]).view(1, 3, 1, 1).to(f'cuda:{device}') for k in ('mean', 'std'))
files = sorted(os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f.lower().endswith(('.jpg', '.png')))
files = [files[i] for i in np.random.default_rng(0).permutation(len(files))[:most]]
rows, wanted = [], basis['views'].split('+')


@torch.no_grad()
def embed(pictures):
    x = torch.from_numpy(np.stack(pictures)[..., ::-1].copy()).permute(0, 3, 1, 2).float().to(f'cuda:{device}') / 255
    with torch.autocast('cuda', dtype=torch.float16):
        return F.normalize(net((x - mean) / std).float(), dim=1)


for count, path in enumerate(files):
    image = cv2.imread(path)
    H, W = image.shape[:2]
    r = finder.predict(image, device=device, conf=.2, retina_masks=True, verbose=False, max_det=8)[0]
    if r.masks is None:
        continue
    kept = []
    for m, b in zip(r.masks.data.cpu().numpy().astype(bool), r.boxes.xyxy.cpu().numpy()):
        x1, y1, x2, y2 = [int(v) for v in b]
        if m.sum() < 400 or (x2 - x1) * (y2 - y1) > .6 * H * W or any(((m & k[0]).sum() > .6 * min(m.sum(), k[0].sum())) for k in kept):
            continue                                              # specks, the whole table, the same thing twice
        kept.append((m, (x1, y1, x2, y2)))
    for m, (x1, y1, x2, y2) in kept:
        cut = np.dstack([image[y1:y2, x1:x2], m[y1:y2, x1:x2].astype(np.uint8) * 255])
        if min(cut.shape[:2]) < 6:
            continue
        box = (x1 / W, y1 / H, x2 / W, y2 / H)
        got = views(path, box, cut, size, wanted)
        f = torch.cat([F.normalize(embed(got[v][:2]).mean(0, keepdim=True), dim=1) for v in wanted], 1)
        target = F.normalize((F.normalize(f, dim=1).double().cpu() - basis['mean']) @ basis['V'], dim=1)[0].float()
        rows.append((path, box, target))
    if count % 250 == 0:
        print(count, 'of', len(files), 'pictures;', len(rows), 'objects', flush=True)
torch.save(rows, out)
print('done:', len(rows), 'objects of', len(files), 'pictures', flush=True)
