"""data/yolo_protocols/master_hand-core50-gc6d-instrument28: the finished stream seq_hand_core50_gc6d (its first three tasks and test images
unchanged, with the published lab split) and the instruments of instrument28_inc7 as task 4. Class indices 0-249 stay, the instruments follow."""
import json
import os

from build_incremental_protocols import write_meta
from build_sequence_protocol import OUT, write

root, names = os.path.join(OUT, 'master_hand-core50-gc6d-instrument28'), []
for part in ('train', 'test'):
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(root, part, d))       # fails if the stream exists
for source, rename in (('seq_hand_core50_gc6d', None), ('instrument28_inc7', 'instrument28')):
    source, shift = os.path.join(OUT, source), len(names)
    with open(os.path.join(source, 'data.yaml')) as f:
        names += json.loads(f.readline()[len('names: '):])
    for part in ('train', 'test'):
        for f in sorted(os.listdir(os.path.join(source, part, 'images'))):
            stem = os.path.splitext(f)[0]
            with open(os.path.join(source, part, 'labels', stem + '.txt')) as h:
                boxes = [line.split(' ', 1) for line in h]
            name = stem if not rename else f"run{4 if part == 'train' else 0}__color_{rename}_{stem.split('__color_')[1]}"
            write(root, part, name, os.path.join(source, part, 'images', f), [f'{int(c) + shift} {rest}' for c, rest in boxes])
write_meta(root, names, dict(unit='dataset', tasks=['hand', 'core50', 'gc6d', 'instrument28']))
print(len(names), 'classes')
