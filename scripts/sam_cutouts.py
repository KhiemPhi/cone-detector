"""Cut every labelled object out of its frame with SAM 2, the label box as the prompt.

    python scripts/sam_cutouts.py <protocol dir> <split> <out dir> <device> [part] [parts]

Writes one RGBA crop per box (alpha = the mask) as <out>/<image stem>_<box index>.png and a
line per box in <out>/index_<part>.txt: file, class, share of the box that the mask covers.
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import SAM


def main(root, split, out, device, part=0, parts=1, pad=6):
    os.makedirs(out, exist_ok=True)
    images = os.path.join(root, split, 'images')
    labels = os.path.join(root, split, 'labels')
    names = sorted(os.listdir(images))[part::parts]
    model = SAM('weights/sam2.1_b.pt')
    with open(os.path.join(out, f'index_{split}_{part}.txt'), 'w') as index:
        for count, name in enumerate(names):
            stem = os.path.splitext(name)[0]
            file = os.path.join(labels, stem + '.txt')
            if not os.path.exists(file):
                continue
            rows = [line.split() for line in open(file) if line.strip()]
            if not rows:
                continue
            image = cv2.imread(os.path.join(images, name))
            height, width = image.shape[:2]
            boxes = []
            for row in rows:
                x, y, w, h = (float(v) for v in row[1:5])
                boxes.append([(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height])
            result = model(image, bboxes=boxes, device=device, verbose=False)[0]
            if result.masks is None:
                continue
            masks = result.masks.data.cpu().numpy().astype(bool)
            for i, (row, box, mask) in enumerate(zip(rows, boxes, masks)):
                if mask.shape != (height, width):
                    mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
                x1, y1 = max(int(box[0]) - pad, 0), max(int(box[1]) - pad, 0)
                x2, y2 = min(int(box[2]) + pad, width), min(int(box[3]) + pad, height)
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                alpha = mask[y1:y2, x1:x2]
                share = alpha.mean()
                crop = np.dstack([image[y1:y2, x1:x2], alpha.astype(np.uint8) * 255])
                target = f'{stem}_{i}.png'
                cv2.imwrite(os.path.join(out, target), crop)
                index.write(f'{target} {row[0]} {share:.4f}\n')
            if count % 200 == 0:
                print(f'{count} of {len(names)}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else 0, int(a[6]) if len(a) > 6 else 1)
