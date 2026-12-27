# Cone-native detector on CORe50: findings

Last update: 2026-12-22, 04:15 UTC. All numbers are mAP50 in percent on CORe50 `inc10` (10 tasks, 50 objects), one seed, one
NVIDIA L4. "Final" is after task 10, "average" is the mean over the 10 tasks. Config names refer to `configs/yolo26n/`.

Runs still in progress when this was written are marked; their rows are incomplete, not final.

## 1. What the method is

`yolo/cone_native.py`, config `core50_inc10_native_v9_anchor5.json`.

- One YOLO26n (2.5 M weights), nothing frozen, no stored images.
- The box head has one class, "object".
- A class is a cone (mean and 8 rays) over box features of backbone layers 4, 6 and 8; one scatter matrix is shared.
- After every task one ridge map (strength 0.01), fitted on the task's images seen by the previous and the new detector, moves the
  stored cones. A few images made from the cones of old classes take part in the training and in the fit.
- **Anchor** (`anchor_weight`): during every task a linear reader must recover the features of the backbone as it started (ImageNet)
  from the present features. This is the change that made the method competitive.

## 2. Results on the test sessions (3, 7, 10)

| method | after task 8 | final | average | weights | footprint at the end | stores images |
|---|---|---|---|---|---|---|
| crop classifier, trained ViT + anchor (`core50_inc10_anchored_crop`) | 81.3 | 80.3 | 73.0 | 88.3 M | about 360 MB | no |
| crop classifier, frozen ViT | 82.0 | 79.1 | 70.9 | 88.3 M | about 360 MB | no |
| cone-native + anchor 5, 12 epochs after task 1 (`native_v12_fast12`) | 68.4 | 76.8 | 66.2 | 2.5 M | 19 MB | no |
| cone-native + anchor 5, 30 epochs (`native_v9_anchor5`) | 63.7 | 75.7 | 64.7 | 2.5 M | 19 MB | no |
| CL-DETR | 59.1 | 75.0 | 53.9 | about 40 M | about 350 MB | yes, 10 % of every task |
| joint training, YOLO26n | - | 70.6 | - | 2.5 M | - | all |
| YOLO-IOD | 25.1 | 69.2 | 39.3 | about 110 M | about 440 MB | no |
| cone-native + anchor 1 | 60.1 | 64.5 | 60.2 | 2.5 M | 19 MB | no |
| cone-native, no anchor (v3) | 47.1 | 53.2 | 53.0 | 2.5 M | 19 MB | no |
| ERD | 28.3 | 44.6 | 33.9 | about 32 M | about 130 MB | no |

Weights of YOLO26n, ViT-B/16 and MD-DETR are counted from checkpoints; those of CL-DETR, ERD and YOLO-IOD are the published sizes of
the architectures. The cone-native footprint is measured: detector 5.3 MB, cone memory 13.8 MB (double precision; three quarters of
it is the scatter matrix).

### Caveats on these numbers

1. **Halved batch.** When a GPU ran out of memory in the first epoch of a task, ultralytics halved the batch (32 to 16) and went on
   with only a warning. Affected: `native_v9_anchor5` task 5, `native_v12_fast12` task 10, `native_v10_clips_task1` tasks 4 and 5.
   Both headline cone-native rows therefore have one task trained with twice the steps and need a clean rerun. Since 2026-12-22
   `cone_native.py` stops with an error instead.
2. **Settings were chosen on the test set** (anchor weight, pre-training variants, transport fits). The baselines ran once with
   published settings. The margin over CL-DETR (75.7 or 76.8 against 75.0) is within what this could explain. See section 6.
3. One seed, one dataset. The anchor method has not been run on GC6D, the instruments or the multi-dataset streams.

## 3. What was learnt about the features

Naming of labelled test boxes among all 50 classes with cones written from labelled training boxes (`scripts/ssl_probe.py`):

| backbone | naming |
|---|---|
| ImageNet start | 65.7 |
| cone-native v3 after task 1 / task 10 | 55.6 / 61.7 |
| cone-native + anchor 5 after task 1 / task 6 / task 10 | 69.0 / 72.7 / 76.0 |
| joint training | 77.0 |

- Detector training weakens the features for naming; the anchor prevents it.
- Held-out frames of the training sessions (`scripts/held_out_scores.py`): anchor 5 goes from 98.8 after task 1 to 92.0 at the end,
  the test score at the end is 75.7. Forgetting costs about 7 points, unseen backgrounds another 16. These frames are neighbours of
  training frames in the same clips and cannot replace a validation set.

## 4. What did not help

- **Label-free pre-training** (`yolo/cone_ssl.py`). Best probe: JEPA through time + ranking within a session on all clips, 70.3 (87.3
  within a task). Detectors started from it, with the anchor: 70.8 final (all clips), 63.7 (task-1 clips only), against 75.7 from
  ImageNet. Ranking alone: 69.9 and 65.9. On task-1 clips only, the pre-training lowers the probe to 56.4. The first attempt without
  an anchor destroyed the features (12-14).
- **Other ways to fit the transport** (`scripts/transport_study.py`, 8 tasks, naming of test boxes): the run's ridge 0.01 gives 67.0;
  weighting boxes near the cones 67.2; ridge 0.1 64.7; ridge 1 47.7; gain and offset 35.4; cell-level maps 39-44. One move straight
  from the detector of each task (`scripts/transport_direct_test.py`) 51.6-57.7. Cones rewritten from real images (not allowed)
  72.9; the gap is in the oldest task (45.0 against 73.4). A fit that wins on one step can lose over eight (ridge 1).
- **Parts and recipes** (`yolo/cone_parts.py`, versions 6 and 7), a rebuild side task, slower backbone rates, more made images: all
  below version 3 or without gain.

## 5. Training time and training in the order of recording

Shorter schedule: 12 epochs from task 2 on (`later_epochs`) is at least as good as 30 (table in section 2).

Streamed training (`stream`, `stream_updates`, `stream_buffer`): frames arrive 16 at a time in the order of recording; a step has
the 16 newest frames and 16 mosaics from a reservoir buffer of 256 earlier frames of the task; cones are written and the map is
fitted from the buffer only; the buffer is emptied at the end of the task. No step uses a frame that has not arrived.

Test sessions, all from the same task-1 detector:

| run | after task 8 | final | average |
|---|---|---|---|
| shuffled, 12 epochs | 68.4 | 76.8 | 66.2 |
| streamed, 12 looks per frame, buffer | 65.4 | 71.9 | 62.5 |
| streamed, 12 looks, no buffer | 66.5 | 68.2 | 61.5 |
| streamed, 4 looks, buffer | 64.0 | 59.1 | 60.4 |

Speed alone on one L4 (`scripts/live_benchmark.py`):

| measure | value |
|---|---|
| steps per second, task 1 / later tasks | 3.8 (121 images/s) / 2.4 (76 images/s) |
| camera | 20 frames/s, every tenth kept: 16 kept frames every 8 s |
| steps that fit per arrival | 17, about 34 looks per frame |
| task 1 at camera pace | recording 486 s, training ends 7 s after the last frame, 3 s behind (median), GPU busy 60 % |
| task 2 at camera pace | recording 459 s, training ends 23 s after the last frame, 5 s behind (median), GPU busy 91 % |
| work around training, per task | about 50 s (images of old classes 28 s, boxes of the previous detector 9 s, cones 8-13 s) |

Deployment estimate: the training sessions are 400 clips of 15 s, 100 minutes of camera time (handling between clips not counted).
Shuffled training is about 4.5 min for task 1 and about 4 min for each later task with the work around it, about 40 min in all
(worked out from the measured step speeds, not timed as one run). Training a task while the next one is recorded gives the shuffled
score in about 105 minutes of wall clock.

## 6. Validation protocol

`scripts/build_validation_protocol.py data/yolo_protocols/core50_inc10 11` takes training session 11 out of training and scores on
it (1,500 frames, all 50 objects, a background no training frame has). The test sessions are not in it. Classes and task order are
unchanged. Settings are to be chosen here; the test sessions are for the final number only.

Session 11 (task 1 of the first three runs is one shared detector, shuffled, 30 epochs):

| after task | shuffled, 12 epochs | streamed, 12 looks | streamed, 4 looks | camera pace, streamed from task 1 |
|---|---|---|---|---|
| 1 | 49.8 | 49.8 | 49.8 | 52.9 |
| 2 | 73.5 | 66.9 | 66.3 | 62.3 |
| 3 | 75.4 | 70.7 | 69.6 | in progress |
| 4 | 80.4 | 75.8 | 68.5 | |
| 5 | 78.9 | in progress | 73.3 | |
| 6 | in progress | | 74.7 | |

Streaming costs about 5 points against shuffled at the same number of looks. At camera pace, task 1 in one pass beats 30 shuffled
epochs by 3 points, but task 2 is 4-11 points below the other runs: more steps on the same 16 frames are not better.

## 7. Open

- Clean reruns of the two headline cone-native rows (caveat 1), more seeds, and GC6D / the multi-dataset streams.
- Unseen backgrounds are the largest remaining loss (section 3).
- Unknown objects in the test images are named as known ones early in the stream; there is no "none of these" answer yet.
- Whether pre-training may use unlabelled images beyond the current task is undecided; runs that do are yardsticks only.

## The cone head with grid cones (26-27 December 2026)

Scripts: `cell_cache.py` (what each saved detector sees in a box), `cell_stream.py` (the head replayed over the stream), `cell_test.py` (real
test set, the detector's own boxes). The head is trained beside the finished detectors of a stream, task by task, on the current task's images only.

**Head**: reads the 7 x 7 backbone grid of a box (layers 4, 6, 8) with learned weights per cell, 128 numbers, 0.90 M weights. A head that reads the
detector's prediction points does not work beside a class-agnostic detector (14 % naming against 58.7 % for the box average).
**Grid cones**: per class up to 24 average 7 x 7 grids, never single boxes, compressed to 512 numbers on shared directions, moved by one linear
map per cell. They give imagined old boxes for the head's training and, seen by the old and new detector, extra pairs for the map that moves the cones.

Final test mAP50 (after all tasks; one run unless noted):

| | average of 4 | CORe50 | GC6D | lab | surgery |
|---|---|---|---|---|---|
| cone-native before | 63.1 | 76.4 (3 detector seeds) | 39.9 | 95.2 | 41.1 |
| head without grid cones | - | 76.3 (3) | 46.7 | 72.5 | 38.3 |
| head + grid cones | 67.3 | 79.3 +- 0.3 (3) | 48.3 | 96.5 | 45.1 |

- GC6D: head's cones alone; without the imagined pairs in the map 47.6 and 47.3 (two head seeds, one detector). The other three: head and box
  average together. Images outside the test set made this choice. After tasks 1, 3, 5, 8: 28.4, 30.4, 37.5, 45.3 (YOLO-IOD 39.2, 42.9, 33.5, 43.9, 46.3 at the end).
- The imagined pairs matter when a task is small: lab validation, head alone 67.5 -> 96.4.
- GC6D was graded several times on the test set while the method was developed; settings were chosen on held-out scenes. New detector seeds are still needed.

Did not help: predicting the next view, with or without the camera motion (60.4-60.7 against 60.7 % naming; `future=`); note that the dataset's
`cam_*_w2c` is camera -> room. Longer training; stronger rehearsal of look-alikes. Reading at 960 pixels gives +5 points of naming but would lift any
method, so it is not used.

Where AP is lost (test set, diagnosis only): GC6D 45.6, with right names 79.8; surgery 45.1, with right names 96.6 (99 % of the tools are found).
Surgery, naming on the last quarter of the training clips: stream 67.5, head trained on all tasks at once 73, DINOv2-L 84.1.
