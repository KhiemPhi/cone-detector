"""Can the YOLO26n box feature copy a frozen teacher's crop feature? (all classes at once: a yardstick, not the continual run)

    python scripts/distill_probe.py <device> <student init> [size=640] [epochs=30] [teacher=vit_large_patch14_dinov2.lvd142m@448]

The backbone and a small head are trained so that the head's output for a box matches the teacher's feature of that box's
crop. Then the test boxes are named by cones in the teacher's space, written from the teacher's features of the training boxes.
"""
import os
import sys

import numpy as np
import timm
import torch
import torch.nn.functional as F

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from robust_probe_load import load                       # noqa: E402
from teacher_probe import features as crop_features     # noqa: E402
from yolo.clutter import Objects, compose                         # noqa: E402
from yolo.cone_ssl import backbone, box_features, colours   # noqa: E402
from yolo.crop_memory import CropMemory                  # noqa: E402
from yolo.data import DataManager                        # noqa: E402


STRONG, gen = bool(os.environ.get('STRONG')), torch.Generator().manual_seed(0)


def teacher_features(name, parts, device):
    file = f'logs/teacher/{name.replace("@", "_")}_surgery.pt'
    if os.path.exists(file):
        return torch.load(file)
    model, _, size = name.partition('@')
    net = timm.create_model(model, pretrained=True, num_classes=0, img_size=int(size)).to(device).eval()
    cfg = net.pretrained_cfg
    out = {k: crop_features(net, items, int(size), cfg['mean'], cfg['std'], device) for k, items in parts.items()}
    os.makedirs('logs/teacher', exist_ok=True)
    torch.save(out, file)
    return out


def rows(items):
    return [(p, tuple(b[1:])) for p, boxes in items for b in boxes]


def student(model, head, x, b, size):
    rois = torch.cat([torch.arange(len(b), device=b.device)[:, None].float(), b], 1)
    return head(box_features(backbone(model, x), rois, size))


@torch.no_grad()
def embed(model, head, items, size, device):
    out = []
    for x, b in torch.utils.data.DataLoader(Objects(rows(items), size), 32, num_workers=6):
        out.append(student(model, head, x.to(device), b.to(device), size).double().cpu())
    return torch.cat(out)


def accuracy(memory, q, y, classes):
    return 100 * (memory.probabilities(q, classes)['fused'].argmax(1) == y).mean()


def main(device, init, size=640, epochs=30, teacher='vit_large_patch14_dinov2.lvd142m@448', root='data/yolo_protocols/instrument28_inc7_timesplit'):
    device = f'cuda:{device}'
    torch.cuda.set_device(device)
    data = DataManager(dict(data_path=root, dataset='instrument28', split='inc7'))
    parts = dict(train=[x for t in range(data.nb_tasks) for x in data.task_images(t)[0]],
                 held=[x for t in range(data.nb_tasks) for x in data.task_images(t)[1]], test=data.test)
    classes = list(range(len(data.classes)))
    if teacher.endswith('.pt'):                              # a table of targets (scripts/teacher_table.py)
        table = {k.split('__', 1)[-1]: v for k, v in torch.load(teacher).items()}
        parts = {k: [x for x in v if x[1]] for k, v in parts.items()}
        target = {k: (torch.cat([table[os.path.basename(p).split('__', 1)[-1]] for p, _ in v]).double(), np.array([b[0] for _, boxes in v for b in boxes])) for k, v in parts.items()}
    else:
        target = teacher_features(teacher, parts, device)
    memory = CropMemory(target['train'][0].shape[1], 8)
    memory.write(*target['train'])
    print(f'teacher: held-out {accuracy(memory, target["held"][0], target["held"][1], classes):.1f}, test {accuracy(memory, target["test"][0], target["test"][1], classes):.1f}', flush=True)

    model = load(init).to(device)
    model.eval()                                             # batch-norm statistics stay as they are
    for p in model.parameters():
        p.requires_grad_(True)
    width = F.normalize(target['train'][0], dim=1).shape[1]
    with torch.no_grad():
        x, b = Objects(rows(parts['train'][:1]), size)[0]
        dim = box_features(backbone(model, x[None].to(device)), torch.cat([torch.zeros(1, 1), b[None]], 1).to(device), size).shape[1]
    head = torch.nn.Sequential(torch.nn.Linear(dim, 2048), torch.nn.GELU(), torch.nn.Linear(2048, width)).to(device)
    goal = F.normalize(target['train'][0].float(), dim=1)
    train = Objects(rows(parts['train']), size)
    loader = torch.utils.data.DataLoader(torch.utils.data.StackDataset(train, torch.arange(len(train))), 32, shuffle=True, num_workers=8, drop_last=True)
    optimiser = torch.optim.AdamW([dict(params=model.parameters(), lr=2e-4), dict(params=head.parameters(), lr=1e-3)], weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [2e-4, 1e-3], total_steps=epochs * len(loader), pct_start=.1)
    for epoch in range(epochs):
        total = 0.
        for (x, b), i in loader:
            x, b, t = x.to(device), b.to(device), goal[i].to(device)
            x = colours(x)
            flip = torch.rand(len(x), device=device) < .5        # mirrored frames, boxes with them
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            b = torch.where(flip[:, None], torch.stack([size - 1 - b[:, 2], b[:, 1], size - 1 - b[:, 0], b[:, 3]], 1), b)
            if STRONG:                                           # the target does not depend on hand, table or angle: change them
                x, b = compose(x.cpu(), b.cpu(), gen, 2, move=.5)
                x, b = x.to(device), b.to(device)
                for _ in range(int(torch.randint(4, ()))):       # quarter turns of the whole frame
                    x = torch.rot90(x, 1, (2, 3))
                    b = torch.stack([b[:, 1], size - 1 - b[:, 2], b[:, 3], size - 1 - b[:, 0]], 1)
            b = (b + (torch.rand_like(b) - .5) * .06 * (b[:, 2:] - b[:, :2]).repeat(1, 2)).clamp(0, size - 1)
            with torch.autocast('cuda', dtype=torch.float16):
                z = student(model, head, x, b, size)
            z = F.normalize(z.float(), dim=1)
            same = 1 - (z * t).sum(1).mean()                     # the box's own teacher feature
            relation = F.mse_loss(z @ z.T, t @ t.T)              # and the teacher's similarities inside the batch
            loss = same + 10 * relation
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += same.item()
        line = f'epoch {epoch + 1}: 1 - cosine {total / len(loader):.3f}'
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            held, test = embed(model, head, parts['held'], size, device), embed(model, head, parts['test'], size, device)
            line += f'; cones of the teacher: held-out {accuracy(memory, held, target["held"][1], classes):.1f}, test {accuracy(memory, test, target["test"][1], classes):.1f}'
            if epoch + 1 == epochs:
                own = CropMemory(width, 8)
                own.write(embed(model, head, parts['train'], size, device), target['train'][1])
                line += f'; cones of the student: held-out {accuracy(own, held, target["held"][1], classes):.1f}, test {accuracy(own, test, target["test"][1], classes):.1f}'
        print(line, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(int(a[1]), a[2], int(a[3]) if len(a) > 3 else 640, int(a[4]) if len(a) > 4 else 30, *(a[5:7]))
