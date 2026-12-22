"""Real test mAP50 of a cone-native run after task T, with the cones of a subset of the layers. CPU.  python scripts/native_regrade.py <run dir> <T>"""
import os, sys
exec(open('scripts/native_diagnose.py').read().split("test, ytest = pick")[0].replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", "'.'"))
exec(open('scripts/native_layers_test.py').read().split("def part")[1].split("print('classes")[0].join(["def part", ""]))
from yolo.crop_memory import name_boxes
from yolo.detector import predict
from yolo.evaluation import score
seen = data.seen(T - 1)
found = predict(YOLO(f'{run}/runs/task{T}/weights/last.pt'), data.test, args)
f = feats(net(T), [(p, b[:, 1:5]) for (p, _), b in zip(data.test, found) if len(b)])
for name, a, b in (('all layers', 0, 768), ('layers 4, 6, 8', 0, 512), ('layers 6, 8', 128, 512), ('layer 8', 256, 512)):
    r = score(name_boxes(found, part(memory(T), a, b).probabilities(f[:, a:b], seen)['fused'], seen), data.ground_truth, data.tasks[:T])
    print(f'{name:<16} mAP50 {r["mAP50"]}  by task {r["mAP50_by_task"]}', flush=True)
