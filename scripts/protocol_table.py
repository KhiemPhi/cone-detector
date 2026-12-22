"""One row per method from results.json files: python scripts/protocol_table.py logs/yolo26n/gc6d/inc10/*/seed0 logs/baselines/gc6d/inc10/*/seed0

final, average over the tasks, final mAP50 of the classes of earlier tasks (old) and of the last task that brought classes (new), forgetting =
mean over the earlier tasks of (best mAP50 of its classes so far - final one).
Streams over several datasets: the main number is dataset_mean, the mean of the mAP50 on every dataset's own test images, after the last task;
average is that number averaged over the tasks; all_classes is the plain mAP50, in which GraspClutter6D has most of the classes.
"""
import json
import os
import sys

import numpy as np


def dataset_mean(by_dataset, t, n_tasks):
    """over the datasets trained on so far (one task: joint training on all)"""
    return float(np.mean(list(by_dataset.values())[:t + 1 if n_tasks > 1 else None]))


def row(result):
    steps = [s.get('fused') or s['detector'] for s in result['steps']]
    by, size = [s['mAP50_by_task'] for s in steps], [len(t) for t in result['tasks']]
    have = [t for t in range(len(steps)) if by[-1][t] is not None]
    old = have[:-1]
    out = dict(tasks=f"{len(steps)}/{len(size)}", final=steps[-1]['mAP50'], average=np.mean([s['mAP50'] for s in steps]))
    if old:
        out.update(old=np.average([by[-1][t] for t in old], weights=[size[t] for t in old]), new=by[-1][have[-1]],
                   forgetting=np.mean([max(b[t] for b in by[t:]) - by[-1][t] for t in old]))
    if 'by_dataset' in steps[-1]:
        mean = [s.get('dataset_mean', dataset_mean(s['by_dataset'], t, len(size))) for t, s in enumerate(steps)]
        return dict(tasks=out['tasks'], dataset_mean=mean[-1], average=np.mean(mean), **steps[-1]['by_dataset'], all_classes=steps[-1]['mAP50'], pooled=steps[-1].get('pooled'))
    return out


if __name__ == '__main__':
    rows = {}
    for d in sys.argv[1:]:
        if os.path.exists(os.path.join(d, 'results.json')):
            with open(os.path.join(d, 'results.json')) as f:
                rows['/'.join(os.path.normpath(d).split(os.sep)[-4:-1])] = row(json.load(f))
    columns = list(dict.fromkeys(k for r in rows.values() for k in r))
    print('| run | ' + ' | '.join(columns) + ' |\n|' + '---|' * (len(columns) + 1))
    for name, r in rows.items():
        print(f'| {name} | ' + ' | '.join('' if r.get(k) is None else r[k] if isinstance(r[k], str) else f'{r[k]:.2f}' for k in columns) + ' |')
