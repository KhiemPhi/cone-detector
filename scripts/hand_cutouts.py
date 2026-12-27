"""Cut the hands out of the training frames with YOLOE prompted by the words "hand" and "gloved hand".

    python scripts/hand_cutouts.py <protocol dir> <instrument cut-out dir> <out dir> <device> [part] [parts]

Writes one RGBA crop per frame (alpha = the hand without the instrument's pixels) and a line per crop in
<out>/index_<part>.txt: file, the grip point in the crop (where the hand met its instrument), the hand's area.
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLOE

WORDS = ['hand', 'gloved hand']


def main(root, cuts, out, device, part=0, parts=1, split='train', pad=6):
    os.makedirs(out, exist_ok=True)
    images = os.path.join(root, split, 'images')
    labels = os.path.join(root, split, 'labels')
    model = YOLOE('weights/yoloe-11l-seg.pt')
    model.set_classes(WORDS, model.get_text_pe(WORDS))
    names = sorted(os.listdir(images))[part::parts]
    with open(os.path.join(out, f'index_{split}_{part}.txt'), 'w') as index:
        for count, name in enumerate(names):
            stem = os.path.splitext(name)[0]
            image = cv2.imread(os.path.join(images, name))
            height, width = image.shape[:2]
            result = model.predict(image, device=device, conf=.25, retina_masks=True, verbose=False)[0]
            if result.masks is None:
                continue
            hand = result.masks.data.cpu().numpy().astype(bool).any(0)
            if hand.shape != (height, width):
                hand = cv2.resize(hand.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
            tool = np.zeros((height, width), bool)                       # the instrument, from its own cut-out
            for i, line in enumerate(l for l in open(os.path.join(labels, stem + '.txt')) if l.strip()):
                file = os.path.join(cuts, f'{stem}_{i}.png')
                if not os.path.exists(file):
                    continue
                x, y, w, h = (float(v) for v in line.split()[1:5])
                x1, y1 = max(int((x - w / 2) * width) - pad, 0), max(int((y - h / 2) * height) - pad, 0)
                alpha = cv2.imread(file, cv2.IMREAD_UNCHANGED)[..., 3] > 127
                tool[y1:y1 + alpha.shape[0], x1:x1 + alpha.shape[1]] |= alpha
            hand &= ~cv2.dilate(tool.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if hand.sum() < 4000 or not tool.any():
                continue
            near = hand & cv2.dilate(tool.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
            if near.sum() < 200:                                         # the hand does not hold the instrument here
                continue
            ys, xs = np.where(near)
            gx, gy = xs.mean(), ys.mean()
            ys, xs = np.where(hand)
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            crop = np.dstack([image[y1:y2, x1:x2], hand[y1:y2, x1:x2].astype(np.uint8) * 255])
            cv2.imwrite(os.path.join(out, stem + '.png'), crop)
            index.write(f'{stem}.png {gx - x1:.1f} {gy - y1:.1f} {int(hand.sum())} {x1} {y1}\n')
            if count % 200 == 0:
                print(f'{count} of {len(names)}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else 0, int(a[6]) if len(a) > 6 else 1, a[7] if len(a) > 7 else 'train')
