"""Held-out streams for the instruments: of every instrument one whole video (1, 2 or 3 in turn) is the test set,
its other videos are the training set. Tasks stay as in the time-split protocol.

    python scripts/make_heldout_streams.py <time-split protocol dir> <new protocol dir>
"""
import os
import re
import shutil
import sys

src, out = sys.argv[1:3]
names = sorted(os.listdir(os.path.join(src, 'train', 'images')) + os.listdir(os.path.join(src, 'test', 'images')))
tools = sorted({re.match(r'run\d+__color_(.+)_(\d)_\d+\.jpg', n).group(1) for n in names})
held = {t: 1 + i % 3 for i, t in enumerate(tools)}
run = {re.match(r'(run\d+)__color_(.+)_(\d)_\d+\.jpg', n).group(2): n.split('__')[0] for n in os.listdir(os.path.join(src, 'train', 'images'))}   # the task of an instrument
count = dict(train=0, test=0)
for part in ('train', 'test'):
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(out, part, d), exist_ok=True)
for old in ('train', 'test'):
    for n in sorted(os.listdir(os.path.join(src, old, 'images'))):
        tool, video = re.match(r'run\d+__color_(.+)_(\d)_\d+\.jpg', n).groups()
        part = 'test' if int(video) == held[tool] else 'train'
        new = run[tool] + '__' + n.split('__', 1)[1]            # frames of the old test part carry no task in their name
        target = os.path.join(out, part, 'images', new)
        if not os.path.lexists(target):
            os.symlink(os.path.realpath(os.path.join(src, old, 'images', n)), target)
        shutil.copy(os.path.join(src, old, 'labels', n[:-4] + '.txt'), os.path.join(out, part, 'labels', new[:-4] + '.txt'))
        count[part] += 1
for n in ('data.yaml', 'schedule.json'):
    if not os.path.lexists(os.path.join(out, n)):
        shutil.copy(os.path.join(src, n), os.path.join(out, n))
print(count, {v: sum(1 for t in held if held[t] == v) for v in (1, 2, 3)})
