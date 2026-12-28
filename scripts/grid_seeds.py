"""How much the final score depends on the head's random start: same saved detectors, other head seeds. Pictures are read once.
python scripts/grid_seeds.py <config> <folder with runs/ and memory_task*.pt> <scratch folder> <seeds, e.g. 0,1,2>"""
import json, os, shutil, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
sys.path.insert(0, '.')
import torch
from main_cone_native import load_settings
from utils.toolkit import seed_all
from yolo import grid_cones as G
from yolo.data import DataManager

config, source, scratch, seeds = sys.argv[1:5]
sys.argv = ['x', '--device', '1', '--config', config]
args = dict(load_settings(), current_seed=0)
data, kept, read = DataManager(args), {}, G.cells_of
def once(nets, items, size, workers=6):
    k = (items[0][0], len(items), len(nets))
    if k not in kept: kept[k] = [x.clone() for x in read(nets, items, size, workers)]
    return [x.clone() for x in kept[k]]
G.cells_of = once
T = data.nb_tasks
for s in map(int, seeds.split(',')):
    d = os.path.join(scratch, f'seed{s}'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d + '/runs')
    for t in range(1, T + 1):
        os.symlink(os.path.abspath(f'{source}/runs/task{t}'), f'{d}/runs/task{t}'); os.symlink(os.path.abspath(f'{source}/memory_task{t}.pt'), f'{d}/memory_task{t}.pt')
    seed_all(s); m = G.GridConeNative(dict(args, log_dir=d), data)
    for t in range(T):
        m.incremental_train()
        if t + 1 < T: m.after_task()
    print('SEED', s, json.dumps({k: round(v['mAP50'], 2) for k, v in m.eval_task().items() if k in ('fused', 'grid_head', 'grid_both', 'grid')}), flush=True)
    shutil.rmtree(d)
