# YOLO26n: results and progress

Last update: 2026-12-15. Config names refer to `configs/yolo26n/`. All numbers are mAP50 in percent after the last task, over all classes
seen, unless stated otherwise. The raw numbers after every task, with mAP50:95 and mAP50 by first-seen task, are in [`yolo26n.json`](yolo26n.json).

The numbers were recorded with the research code this module was ported from. AP is the 101-point COCO average, **not** the VOC all-point AP of
[`expected.md`](expected.md), so the two files cannot be compared directly.

## 1. Methods

| name | detector | classifier | kept between tasks |
|---|---|---|---|
| crop classifier | class-agnostic YOLO26n | frozen ViT-B/16 (ImageNet-21k) on box crops, means and cones | class means, 8 rays per class, one scatter |
| end to end | YOLO26n | its own head x transported class memory on the neck | class means, one scatter, layer moments; with cone replay also features of single objects (section 5) |

## 2. Lab1-Robot

32 recorded robot runs, 31 classes with at least 20 training boxes; 3654 training, 528 held-out and 1068 test images. Every run is split by
time (70/10/20). `blocks`: 4 tasks of 8 runs. `runs`: 32 tasks of one run. Objects that return are labelled again. Initial weights: COCO.

References: joint training **80.56**, fine-tuning on blocks 50.15 (one seed each; fine-tuning on runs was not done).

### Crop classifier (3 seeds, mean ± standard deviation)

| readout | blocks | seeds 0 / 1 / 2 | runs | seeds 0 / 1 / 2 |
|---|---|---|---|---|
| mean (LDA) | 67.64 ± 1.22 | 66.35 / 68.77 / 67.81 | 52.24 ± 0.25 | 52.03 / 52.51 / 52.18 |
| cones | 68.37 ± 1.41 | 66.91 / 69.73 / 68.46 | 50.77 ± 0.82 | 50.04 / 51.66 / 50.62 |
| **fused** | **75.17 ± 0.84** | 74.32 / 75.99 / 75.21 | **62.39 ± 0.87** | 63.37 / 61.70 / 62.11 |
| fused, ViT-S/16 encoder | 74.28 ± 0.89 | 73.37 / 75.15 / 74.33 | - | - |

Fusing the cones adds 7.5 points on blocks and 10.2 on runs, in every seed. Cones alone are about level with the mean.

### End to end (1 seed): detector / with memory

| run | config | block 1 | block 2 | block 3 | block 4 |
|---|---|---|---|---|---|
| memory | `robot_blocks_e2e` | 47.15 / 46.86 | 59.49 / 61.05 | 54.11 / 55.55 | 48.96 / 51.73 |
| + projection | `robot_blocks_e2e_projection` | 47.15 / 46.86 | 63.40 / 63.05 | 61.86 / 65.10 | 47.56 / 50.82 |
| + projection + cone replay | `robot_blocks_e2e_projection_replay` | 47.15 / 46.86 | 64.14 / 64.22 | 67.25 / 67.63 | 55.95 / 57.80 |

On `runs`, the memory-only variant (`robot_runs_e2e`) ends at 6.42 / 8.09. It has neither projection nor cone replay.

mAP50 of the best variant (with memory) by the block in which a class first appeared:

| | block 1 classes | block 2 classes | block 3 classes | block 4 classes |
|---|---|---|---|---|
| after block 1 | 46.86 | - | - | - |
| after block 2 | 64.31 | 63.58 | - | - |
| after block 3 | 66.06 | 66.41 | 73.71 | - |
| after block 4 | 51.47 | 47.11 | 78.29 | 99.86 |

The drop after block 4 is in the classes of blocks 1 and 2; block 3 does not lose. The cause is not known yet.

## 3. VOC 2007 and CORe50, crop classifier (1 seed)

Initial weights: ImageNet classification (`yolo26n-cls.pt`). COCO detection weights are not used here because COCO contains the VOC classes.

| split | fine-tuning | mean | cones | fused | joint |
|---|---|---|---|---|---|
| VOC 10+10 | 29.99 | 59.66 | 60.42 | 64.86 | 66.50 † |
| VOC 15+5 | 11.00 | 53.27 | 53.85 | 58.41 | 68.02 † |
| VOC 19+1 | 3.01 | 42.87 | 43.61 | 46.71 | 68.41 † |
| CORe50 nc | 2.20 | 71.82 | 70.08 | 73.20 | 70.04 |
| CORe50 ni | 64.32 | 63.23 | 62.24 | 66.43 | 72.79 |

† Not a true upper bound. These runs list an image once per task, each time with that task's labels only, so objects are partly unlabelled
(10+10: 1109 of 5011 images appear twice with different labels). The code here merges the labels; the joint runs have to be repeated.

On CORe50 `nc` the fused result is above joint training, which is a one-head detector with another classifier; with one seed this is not
evidence of an advantage.

## 4. Check of the ported code

The code in this repository was run on the detectors trained with the research code (training skipped, everything else computed again).

| config (seed 0) | status |
|---|---|
| `robot_blocks_e2e_projection_replay` | identical mAP50 after all four blocks, detector and with memory |
| `robot_blocks_crop` | identical mAP50 for all three readouts after block 1; blocks 2 to 4 not checked yet |

The labels written by `scripts/build_yolo_protocols.py` for VOC 10+10 and CORe50 agree with the original ones up to rounding (1e-6).

**Training with the ported code has not been checked yet.**

## 5. Known limits

- **Cone replay of the end-to-end detector is not exemplar-free.** It keeps class-branch features of up to 300 objects per class and task (12418 vectors
  per level after block 4) and fits the cones again before every task. The crop classifier and the Faster R-CNN code do not do this.
- Those features are also not transported, so features of block 1 are replayed into the detector of block 4 as they were.
- All end-to-end results, the references and the public data have one seed.
- The crop classifier needs a ViT next to the detector. It is not a nano-sized system.

## 6. Progress

Done

- [x] Crop classifier on Lab1-Robot, blocks and runs, 3 seeds
- [x] Crop classifier on VOC 10+10, 15+5, 19+1 and CORe50 ni, nc, 1 seed
- [x] End to end on blocks: memory, + projection, + cone replay, 1 seed
- [x] End to end on runs: memory only, 1 seed
- [x] Code ported to this repository

To do, in this order

- [ ] Find the cause of the drop after block 4
- [ ] Store rays and norms instead of object features for cone replay, transport them, and repeat `robot_blocks_e2e_projection_replay`
- [ ] `robot_runs_e2e_projection_replay`: projection and cone replay on 32 tasks
- [ ] Seeds 1 and 2 for the best end-to-end variant, joint training and fine-tuning
- [ ] Fine-tuning on runs
- [ ] VOC joint training with merged labels
- [ ] Lab1-Clean with YOLO26n (so far only Faster R-CNN)
