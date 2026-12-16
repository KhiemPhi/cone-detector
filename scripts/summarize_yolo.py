"""Prints a table of every finished YOLO26 run under logs/yolo26n (mAP50 after the last task)."""
import glob
import json

columns = ['detector', 'memory', 'mean', 'cones', 'fused', 'boxes_only']
print('| dataset | split | run | seed |', ' | '.join(columns), '|\n' + '|---' * (4 + len(columns)) + '|')
for f in sorted(glob.glob('logs/yolo26n/*/*/*/seed*/results.json')):
    with open(f) as h:
        r = json.load(h)
    if len(r['steps']) < len(r['tasks']):
        continue
    s, last = r['settings'], r['steps'][-1]
    print('|', ' | '.join([s['dataset'], s['split'], s['prefix'], str(s['current_seed'])] + [f"{last[k]['mAP50']:.2f}" if k in last else '-' for k in columns]), '|')
