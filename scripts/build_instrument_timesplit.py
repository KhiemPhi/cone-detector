"""Surgery stream with a time split, as for the robot data: the last 30 % of every video are test frames, the 3 frames before them
are dropped, the rest is training. Every video (table, cloth, gloved hand) is then on both sides.
Why: with one whole video held out, joint training itself names 8 % of the test objects right (88 % on held-out frames of the
training videos), so that split measures transfer to a new video and not continual learning.
python scripts/build_instrument_timesplit.py data/yolo_protocols/instrument28_inc7   ->   ..._timesplit"""
import json, os, re, shutil, sys
src = os.path.abspath(sys.argv[1])
dst, SHARE, GAP = src + '_timesplit', .3, 3
task = {}                                                         # class name -> task number, from the training files
videos = {}
for part in ('train', 'test'):
    for name in os.listdir(f'{src}/{part}/images'):
        run, cls, video, frame = re.match(r'run(\d+)__color_(.+)_(\d+)_(\d+)\.', name).groups()
        if part == 'train':
            task[cls] = int(run)
        videos.setdefault((cls, int(video)), []).append((int(frame), part, name))
for part in ('train', 'test'):
    for d in ('images', 'labels'):
        os.makedirs(f'{dst}/{part}/{d}', exist_ok=True)
count = dict(train=0, test=0, dropped=0)
for (cls, video), frames in sorted(videos.items()):
    frames.sort()
    cut = len(frames) - int(SHARE * len(frames))
    for i, (frame, part, name) in enumerate(frames):
        if cut - GAP <= i < cut:
            count['dropped'] += 1
            continue
        to = 'test' if i >= cut else 'train'
        new = re.sub(r'^run\d+', 'run0' if to == 'test' else f'run{task[cls]}', name)
        for d, old, f in (('images', name, new), ('labels', os.path.splitext(name)[0] + '.txt', os.path.splitext(new)[0] + '.txt')):
            os.symlink(os.path.realpath(f'{src}/{part}/{d}/{old}'), f'{dst}/{to}/{d}/{f}')
        count[to] += 1
for f in os.listdir(src):
    if os.path.isfile(f'{src}/{f}'):
        shutil.copy(f'{src}/{f}', f'{dst}/{f}')
meta = json.load(open(f'{dst}/schedule.json'))
meta['test'] = 'last 30 % of every video'
meta.pop('test_video', None)
json.dump(meta, open(f'{dst}/schedule.json', 'w'))
print(dst, count, len(videos), 'videos')
