"""Which parts of the class-agnostic box detector go stale in the stream hand -> CORe50 -> GC6D?   python scripts/detector_staleness.py [gpu]

ap       boxes-only AP50 and recall (score > .25) of the detectors after tasks 1-3 on test images of each dataset
channels correlation of every channel's activations (same image positions) before and after a task, per layer
swap     the newest detector with one part taken from the previous one: does that bring the old boxes back?
"""
import copy
import json
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from ultralytics import YOLO

torch.cuda.set_per_process_memory_fraction(.16)
from yolo.data import DataManager
from yolo.detector import letterbox, predict
from yolo.evaluation import box_iou, score

RUN, SETS = 'logs/yolo26n/sequence/hand-core50-gc6d/crop_classifier/seed0/runs/task%d/weights/last.pt', ['hand', 'core50', 'gc6d']
data = DataManager(dict(dataset='sequence', split='hand-core50-gc6d', data_path='data/yolo_protocols/seq_hand_core50_gc6d'))
rng, items = np.random.default_rng(0), {}
for d in SETS:
    v = [x for x in data.test if f'__color_{d}_' in x[0] and x[1]]
    items[d] = [v[i] for i in sorted(rng.choice(len(v), 400, replace=False))]
out = dict(ap={}, channels={}, swap={})


def test(model, d):
    found = predict(model, items[d], dict(image_size=640))
    truth = [np.array([(0, *b[1:]) for b in boxes], float).reshape(-1, 5) for _, boxes in items[d]]
    hit = total = 0
    for f, g in zip(found, truth):
        f = f[f[:, 5] > .25]
        total += len(g)
        hit += int((box_iou(g[:, 1:], f[:, 1:5]).max(1) >= .5).sum()) if len(f) else 0
    best = [f[box_iou(g[:, 1:], f[:, 1:5]).argmax(1), 5].mean() if len(f) else 0 for f, g in zip(found, truth)]
    return dict(ap50=score(found, truth, [[0]])['mAP50'], recall=round(100 * hit / total, 1), score_on_object=round(float(np.mean(best)), 3))


nets = {t: YOLO(RUN % t) for t in (1, 2, 3)}
weights = {t: copy.deepcopy(nets[t].model.float().state_dict()) for t in nets}   # before predict fuses the layers
assert all(weights[1][k].shape == weights[3][k].shape for k in weights[1])
layers = list(nets[1].model.model)
print([(i, type(m).__name__) for i, m in enumerate(layers)], flush=True)


@torch.no_grad()
def activations(t, d, n=64, positions=40):
    """{layer: (positions, channels)}"""
    net, store, g = nets[t].model.float().cuda().eval(), {}, np.random.default_rng(1)
    hooks = [m.register_forward_hook(lambda _, a, o, i=i: store.setdefault(i, []).append(o)) for i, m in enumerate(list(net.model)[:-1])]
    picks = {}
    for path, _ in items[d][:n]:
        net(letterbox(path, 640)[0][None].cuda())
        for i in store:
            o = store[i][-1]
            if o.dim() == 4 and len(store[i]):
                h = o.shape[2] * o.shape[3]
                q = torch.from_numpy(g.choice(h, min(positions, h), replace=False)).cuda()
                store[i][-1] = o[0].flatten(1)[:, q].T.cpu()
    for h in hooks:
        h.remove()
    return {i: torch.cat(v).double() for i, v in store.items()}


for old, new, on in ((1, 2, 'hand'), (1, 2, 'core50'), (2, 3, 'hand'), (2, 3, 'core50'), (2, 3, 'gc6d')):
    a, b, r = activations(old, on), activations(new, on), {}
    for i in a:
        p, q = (v - v.mean(0) for v in (a[i], b[i]))
        s = (p.norm(dim=0) * q.norm(dim=0))
        c = torch.where(s > 1e-9, (p * q).sum(0) / s.clamp(min=1e-9), torch.zeros_like(s))
        r[i] = dict(median=round(float(c.median()), 3), kept=round(100 * float((c > .8).double().mean()), 1), stale=round(100 * float((c < .3).double().mean()), 1))
    out['channels'][f'{old}->{new} on {on}'] = r
    print(f'channels {old}->{new} on {on}', {i: (v['median'], v['stale']) for i, v in r.items()}, flush=True)

BN = ('running_mean', 'running_var', 'num_batches_tracked')
layer = lambda k: int(k.split('.')[1])
last = len(layers) - 1
parts = dict(nothing=lambda k: False, batchnorm_statistics=lambda k: k.endswith(BN), backbone=lambda k: layer(k) <= 10, neck=lambda k: 10 < layer(k) < last, head=lambda k: layer(k) == last,
             backbone_and_neck=lambda k: layer(k) < last, neck_and_head=lambda k: layer(k) > 10, everything=lambda k: True)
for old, new, test_on in ((1, 2, ('hand', 'core50')), (2, 3, ('hand', 'core50', 'gc6d'))):
    r = out['swap'][f'{new} with parts of {old}'] = {}
    for name, f in parts.items():
        m = YOLO(RUN % new)
        m.model.float().load_state_dict({k: weights[old][k] if f(k) else v for k, v in weights[new].items()})
        r[name] = {d: test(m, d) for d in test_on}
        print(f'{new} with {name} of {old}', json.dumps(r[name]), flush=True)
m = YOLO(RUN % 1)
out['ap'][1] = {d: test(m, d) for d in ('hand',)}
print('after task 1', out['ap'][1])
for rate in (.25, .5, .75):                                        # weights between the two detectors
    m = YOLO(RUN % 3)
    m.model.float().load_state_dict({k: (1 - rate) * v + rate * weights[2][k] if v.is_floating_point() else v for k, v in weights[3].items()})
    out['swap'].setdefault('average of 2 and 3, share of 2', {})[rate] = {d: test(m, d) for d in SETS}
    print('average', rate, json.dumps(out['swap']['average of 2 and 3, share of 2'][rate]), flush=True)
with open('logs/relevance/detector.json', 'w') as f:
    json.dump(out, f, indent=1)
