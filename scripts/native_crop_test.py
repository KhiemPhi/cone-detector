"""Box features from crops run through the backbone, against RoI features of the whole image. Rebuilt cones, naming of test boxes. CPU."""
import os, sys
exec(open('scripts/native_diagnose.py').read().split("test, ytest = pick")[0].replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", "'.'"))
from PIL import Image
USE = (4, 6, 8, 9, 10)

@torch.no_grad()
def crops(m, items, size):
    out = []
    for path, boxes in items:
        with Image.open(path) as im:
            im = im.convert('RGB')
        W, H = im.size
        batch = []
        for x1, y1, x2, y2 in boxes:
            dx, dy = .1 * (x2 - x1), .1 * (y2 - y1)
            x1, y1, x2, y2 = max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + dy)
            l, t = int(x1 * W), int(y1 * H)
            batch.append(torch.from_numpy(np.array(im.crop((l, t, max(int(x2 * W), l + 2), max(int(y2 * H), t + 2))).resize((size, size)))).permute(2, 0, 1).float() / 255)
        h, f = torch.stack(batch), []
        for i in range(11):
            h = m.model[i](h)
            if i in USE:
                f.append(h.mean((2, 3)))
        out.append(torch.cat(f, 1))
    return torch.cat(out)

test, ytest = pick(data.test, 500)
seen = data.seen(T - 1)
k = np.isin(ytest, seen)
train = [pick(data.task_images(t)[0], 300) for t in range(T)]
nets = {'detector after task %d' % T: net(T), 'ImageNet weights, never trained here': YOLO('yolo26n.yaml').load('yolo26n-cls.pt').model.float().eval()}
D = np.cumsum([0, 128, 128, 256, 256, 256])
for name, m in nets.items():
    for kind, f in (('RoI of the image', lambda it: feats(m, it)), ('crop 160', lambda it: crops(m, it, 160)), ('crop 224', lambda it: crops(m, it, 224))):
        if kind.startswith('RoI') and 'ImageNet' in name:
            continue
        ft, tr = f(test), [f(it) for it, _ in train]
        for label, cols in (('4,6,8', slice(0, 512)), ('8', slice(256, 512)), ('9', slice(512, 768)), ('10', slice(768, 1024)), ('6,8,10', None)) if kind != 'RoI of the image' else (('4,6,8', slice(0, 512)), ('4,6,8,9', slice(0, 768))):
            pick_cols = (lambda v: v[:, cols]) if cols is not None else (lambda v: torch.cat([v[:, 128:512], v[:, 768:1024]], 1))
            mem = cn.ConeMemory()
            for v, (_, y) in zip(tr, train):
                mem.write(pick_cols(v), y)
            print(f'{name:<38} {kind:<17} layers {label:<8}', accuracy(mem, pick_cols(ft)[k], ytest[k], seen)['fused'], flush=True)
