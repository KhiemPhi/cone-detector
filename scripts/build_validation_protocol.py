"""A validation copy of a CORe50 protocol: one whole training session is taken out of training and becomes the set that is scored.
Like the test set it has a background no training frame has; the real test sessions (3, 7, 10) are not in it at all.
python scripts/build_validation_protocol.py data/yolo_protocols/core50_inc10 11   ->   data/yolo_protocols/core50_inc10_val11"""
import os, re, shutil, sys
src, session = os.path.abspath(sys.argv[1]), int(sys.argv[2])
dst = f'{src}_val{session}'
for part in ('train', 'test'):
    for d in ('images', 'labels'):
        os.makedirs(f'{dst}/{part}/{d}', exist_ok=True)
count = dict(train=0, test=0)
for name in sorted(os.listdir(f'{src}/train/images')):
    part = 'test' if int(re.search(r'C_(\d+)_', name).group(1)) == session else 'train'
    label = os.path.splitext(name)[0] + '.txt'
    for d, f in (('images', name), ('labels', label)):
        to = f'{dst}/{part}/{d}/{f}'
        if not os.path.lexists(to):
            os.symlink(os.path.realpath(f'{src}/train/{d}/{f}'), to)
    count[part] += 1
for f in os.listdir(src):
    if os.path.isfile(f'{src}/{f}'):
        shutil.copy(f'{src}/{f}', f'{dst}/{f}')
print(dst, count)
