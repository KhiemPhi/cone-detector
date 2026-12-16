# Continual Object Detection with Conic-Hull Class Memories

Code for the class-incremental object detection experiments on PASCAL VOC 2007 and COCO 2017. One Faster R-CNN (ResNet-50 FPN) learns
the classes task by task. No image of an earlier task is kept: each old class is stored as a cone, a few unit rays in the box-head
feature space, and a mean in the backbone feature space.

## 1. Requirements

Python 3.12, CUDA 12.1 and one GPU with 16 GB for VOC. COCO was run on a 32 GB GPU with more than 128 GB of main memory.

```
pip install -r requirements.txt
```

The ImageNet weights of the ResNet-50 are downloaded by torchvision on first use.

## 2. Data

```
bash scripts/download_voc.sh      # data/VOCdevkit/VOC2007
bash scripts/download_coco.sh     # data/coco/{train2017,val2017,annotations}
```

For data stored elsewhere, pass `--data-path`. The incremental splits are built from the official annotations at start-up. A task
contains every training image with an object of its classes, labelled with those classes only. Every tenth image of a task is held out.
Classes are in alphabetical order on VOC and in category-id order on COCO.

## 3. Running

One split:

```
python main.py --device 0 --config configs/voc_5-5.json
```

All experiments:

| experiment | command |
|---|---|
| VOC, eight splits | `bash scripts/run_voc.sh 0` |
| VOC, single scale | `python main.py --config configs/voc_5-5_600.json` (also `10+10`, `10-1`) |
| leave-one-out on VOC 5-5 | `bash scripts/run_ablations.sh 0` |
| COCO 40+40 and 70+10 | `bash scripts/run_coco.sh 0` |
| joint training | `python main.py --config configs/voc_joint.json` or `configs/coco_joint.json` |

In a split name, `10+10` is two tasks, and `10-5` is a first task of 10 classes followed by tasks of 5.

Options: `--seed`, `--save` (keeps `task<k>.pt`; an interrupted run then continues after its last finished task),
`--first-task <file>` (starts from a trained first task), `--ablation <name>`, and for short test runs `--epochs`, `--min-iterations`,
`--max-train`, `--max-test`.

Results are written to `logs/<dataset>/<split>/<run>/seed<k>/results.json` after every task, and `python scripts/summarize.py` prints
all finished runs as a table. A quick check of the installation:

```
python main.py --config configs/voc_5-5.json --prefix test --epochs 1 --min-iterations 0 --max-train 60 --max-test 100
```

This only tests that everything runs; the accuracy stays close to zero.

## 4. Method and code

| part | config keys | file |
|---|---|---|
| Pseudo-labels: confident detections of old classes in the new images | `pseudo_labels`, `pseudo_label_threshold` | `methods/conic_hull.py` |
| Cone replay: the classifier is trained on features sampled from the old cones | `cone_replay`, `rays`, `replay_*` | `methods/cones.py` |
| Focus: more replay for old classes whose cone contains objects of a new class | `focus` | `methods/conic_hull.py` |
| Feature hold: features of regions inside an old cone stay where they were before the task | `feature_hold`, `hold_*` | `methods/training.py` |
| Projection: updates avoid the input directions used by earlier tasks | `projection`, `projection_energy` | `methods/projection.py` |
| Decorrelation: box-head features spread over more directions | `decorrelation` | `methods/training.py` |
| Class memory: LDA on ResNet features, carried through a linear map after every task | `class_memory` | `methods/class_memory.py` |

`methods/conic_hull.py` holds the whole procedure, task by task.

What is stored between tasks: the current detector; per old class 12 + 12 rays, a radius, two norm statistics and one mean; one pooled
scatter matrix; and one second-moment matrix per projected layer. The second moment of the first box-head layer is the largest, with
12545 x 12545 entries. Before a task, the features of some regions of the **new** images are recorded for the feature hold and are
dropped when the task ends.

Settings are the same for all VOC splits. On COCO the projection energy is 0.7 for 40+40 and 0.9 for 70+10.

## 5. Expected results

See [`results/expected.md`](results/expected.md). Final mAP50 on VOC 2007 with class memory:

| 19+1 | 15+5 | 10+10 | 5+15 | 10-5 | 5-5 | 15-1 | 10-1 |
|---|---|---|---|---|---|---|---|
| 78.15 | 75.10 | 74.88 | 74.91 | 72.83 | 69.78 | 72.30 | 61.63 |

Training is not bitwise deterministic on the GPU; two runs of 5-5 differed by 0.5 mAP50.

## 6. YOLO26n

A second set of experiments uses YOLO26n, on recorded robot runs (Lab1-Robot), VOC 2007 and CORe50. It has its own entry point,
`main_yolo.py`, and its code is in `yolo/`. Results, known limits and open work: [`results/yolo26n.md`](results/yolo26n.md).

| `method` in the config | detector | file |
|---|---|---|
| `crop_classifier` | class-agnostic YOLO26n; a class memory of means and cones on a frozen ViT names the boxes | `yolo/crop_memory.py` |
| `end_to_end` | one YOLO26n with pseudo-labels, transported class memory, and optionally projection and cone replay | `yolo/class_memory.py`, `yolo/protection.py` |
| `plain` | fine-tuning, or joint training with `"split": "joint"` | `yolo/learners.py` |

Lab1-Robot is not public. `data/lab1-robot` (or `--data-path`) is a YOLO dataset directory with files named `run<r>__color_<frame>`. The public
tasks are written by

```
python scripts/build_yolo_protocols.py voc data/VOCdevkit/VOC2007
python scripts/build_yolo_protocols.py core50 data/core50
```

One experiment, or all of a group:

```
python main_yolo.py --config configs/yolo26n/robot_blocks_crop.json --seed 0
bash scripts/run_yolo.sh 0 robot      # or: public
```

Results go to `logs/yolo26n/<dataset>/<split>/<run>/seed<k>/`, and `python scripts/summarize_yolo.py` prints the finished runs. Detectors are
always kept. A repeated run uses the detectors it finds there and only evaluates again, so use a new `--prefix` after changing a setting.

The cone replay of `end_to_end` keeps features of single objects and is therefore not exemplar-free, unlike the method above.
