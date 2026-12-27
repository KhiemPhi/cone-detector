"""A finished cone-head-plus-box run graded on the real test set with parts of its cones: head only, box average only, both, and the parts' scores added.
python scripts/part_readout.py <config> <task> [<task> ...]    (reads the saved detectors and memories; trains nothing)"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, '.')
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MEMORY_GB', 4.5)) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
from yolo.cone_native import ConeNative, ConeMemory, box_features, predict, name_boxes
from yolo import learners
from yolo.data import DataManager
from yolo.protocol_scores import step_scores
import yolo.cone_head as cone_head
from ultralytics import YOLO
learners.Plain.score = lambda self, predictions: step_scores(predictions, self.data, self.t)
import main_yolo
sys.argv, tasks = [sys.argv[0], '--config', sys.argv[1]], [int(v) for v in sys.argv[2:]]
s = main_yolo.load_settings(); s = dict(s, current_seed=0)
run = os.environ['RUN']; s['log_dir'] = os.environ['OUT']
d = DataManager(s); H = cone_head.DIM
def part(m, a):
    o = ConeMemory(); o.means = {c: v[a] for c, v in m['means'].items()}; o.rays = {c: v[:, a] for c, v in m['rays'].items()}
    o.counts, o.weights, o.scatter = m['counts'], m['weights'], m['scatter'][a][:, a]; return o
for T in tasks:
    L = ConeNative(dict(s), d); L.t = T - 1; L.weights = f'{run}/runs/task{T}/weights/last.pt'; L.model = YOLO(L.weights)
    m = torch.load(f'{run}/memory_task{T}.pt', weights_only=False); seen = [c for c in d.seen(L.t) if c in m['means']]
    found = predict(L.model, d.test, L.args); net = L.network(L.weights)
    f = box_features([net], [(path, p[:, 1:5]) for (path, _), p in zip(d.test, found)], L.args['image_size'])[0]
    names = dict(both=slice(None), head=slice(0, H), box=slice(H, None))
    p = {k: part(m, a).probabilities(f[:, a], seen)['fused'] for k, a in names.items()}
    def mix(w):
        v = np.log(p['head'] + 1e-12) * w + np.log(p['box'] + 1e-12) * (1 - w); v = np.exp(v - v.max(1, keepdims=True)); return v / v.sum(1, keepdims=True)
    p['added'] = mix(.5)
    for k, v in p.items():
        r = L.score(name_boxes(found, v, seen)); print(f'after task {T} {k:6s} {r["mAP50"]:.1f}  by task', [None if a is None else round(a, 1) for a in r['mAP50_by_task']], flush=True)
