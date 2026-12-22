"""Development sweep of cone_lab on held-out recordings: python scripts/cone_sweep.py core50 gc6d --out name"""
import argparse, itertools, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument('datasets', nargs='+'); p.add_argument('--device', default='1'); p.add_argument('--out', required=True)
p.add_argument('--folds', type=int, nargs='*', default=[0, 2]); p.add_argument('--steps', type=int, nargs='*', default=[0, 3, 6]); p.add_argument('--grid', required=True)
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from scripts.cone_lab import Stream
torch.cuda.set_per_process_memory_fraction(.2)
grid = json.load(open(args.grid))        # [{kind, k: [...], select, read: {name: [values]}}]
rows = {}
for name in args.datasets:
    for fold in args.folds:
        stream = Stream(name, fold)
        for g in grid:
            for k in g['k']:
                start = time.time()
                found = stream.summaries(args.steps, g['kind'], k, g.get('select', 'kmeans'))
                for values in itertools.product(*g['read'].values()):
                    read = dict(zip(g['read'], values))
                    res = [stream.evaluate(found[t], t, **read) for t in args.steps]
                    for b in res[0]:
                        key = json.dumps(dict(kind=g['kind'], k=k, select=g.get('select', 'kmeans'), beta=b[0], soft=b[1], gap=b[2], base_shrink=b[3], **read), sort_keys=True)
                        rows.setdefault(key, {}).setdefault(name, []).append(np.mean([r[b] for r in res], 0).tolist())
                print(name, fold, g['kind'], g.get('select', ''), k, f'{time.time() - start:.0f}s', flush=True)
                json.dump(rows, open(f'logs/novelty/{args.out}.json', 'w'))
