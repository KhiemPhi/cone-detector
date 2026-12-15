# Reference results

Final results after the last task, over all classes. "Detector" is the detector alone, "with memory" adds the class memory in the same
test pass. Each number is one run unless stated otherwise. The numbers were recorded with the research code that this repository was refactored from.

## PASCAL VOC 2007, mAP50 (multi-scale training 640-960, test 800/1333)

| split | config | detector | with memory |
|---|---|---|---|
| 19+1 | `voc_19+1.json` | 77.25 | 78.15 |
| 15+5 | `voc_15+5.json` | 72.94 | 75.10 |
| 10+10 | `voc_10+10.json` | 73.33 | 74.88 |
| 5+15 | `voc_5+15.json` | 73.79 | 74.91 |
| 10-5 | `voc_10-5.json` | 70.52 | 72.83 |
| 5-5 | `voc_5-5.json` | 66.04 | 69.78 |
| 15-1 | `voc_15-1.json` | 70.68 | 72.30 |
| 10-1 | `voc_10-1.json` | 58.64 | 61.63 |

Repeated runs give an idea of the spread: 10+10 with memory has a mean of 74.95 over four runs, and a second run of 5-5 gave
65.41 / 69.26.

## PASCAL VOC 2007, mAP50 (single scale, training and test 600/1000)

| split | config | detector | with memory |
|---|---|---|---|
| 10+10 | `voc_10+10_600.json` | - | 74.98 (mean of 4 runs) |
| 5-5 | `voc_5-5_600.json` | 68.03 | 71.28 |
| 10-1 | `voc_10-1_600.json` | 55.71 | 61.51 |

## Leave-one-out on VOC 5-5, mAP50 (multi-scale)

| run | detector | with memory |
|---|---|---|
| full method | 65.41 | 69.26 |
| `no_projection` | 55.30 | 55.67 |
| `no_pseudo_labels` | 59.47 | 63.70 |
| `no_cone_replay` | 58.98 | 66.53 |
| `no_feature_hold` | 62.03 | 67.19 |
| `no_decorrelation` | 65.06 | 68.72 |
| `no_focus` | 65.67 | 69.42 |

## COCO 2017, AP on val2017 (first task 36 epochs, second task 12, test 800/1333)

| split | config | detector | with memory |
|---|---|---|---|
| 40+40 | `coco_40+40.json` | 34.81 | 34.98 |
| 70+10 | `coco_70+10.json` | 36.53 | 36.48 |
| joint, plain Faster R-CNN | `coco_joint.json` | 39.96 | - |
