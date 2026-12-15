"""Prints a table of every finished run under logs/ (final task)."""
import glob
import json

print('| dataset | split | run | seed | mAP50 detector | mAP50 with memory | COCO AP detector | COCO AP with memory |')
print('|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob('logs/*/*/*/seed*/results.json')):
    with open(f) as h:
        r = json.load(h)
    if len(r['steps']) < len(r['tasks']):
        continue
    s, last = r['settings'], r['steps'][-1]
    m50 = [f"{last[k]['mAP50']:.2f}" if k in last else '-' for k in ('detector', 'memory')]
    coco = [f"{last[k]['coco']['all']['AP']:.2f}" if 'coco' in last.get(k, {}) else '-' for k in ('detector', 'memory')]
    print('|', ' | '.join([s['dataset'], s['split'], s['prefix'], str(s['seed'])] + m50 + coco), '|')
