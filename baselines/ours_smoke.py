"""Our method under the two-task test of the baselines (common.py --held-out): same first n training images per task, same epochs,
scored on the held-out training images of the trained tasks.

    python baselines/ours_smoke.py --config configs/yolo26n/gc6d_inc10_crop.json --prefix smoke_ours --epochs 12 --max-tasks 2 --max-train 1000 --device 1
Batch 16 instead of 64, to fit beside another run.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main_yolo import load_settings, run

settings = load_settings()
os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])
import numpy as np
import torch

from yolo import data

torch.cuda.set_per_process_memory_fraction(5.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)


class HeldOut(data.DataManager):
    def __init__(self, args):
        super().__init__(args)
        self.test = sum((self.task_images(t)[1] for t in range(args['max_tasks'])), [])
        self.ground_truth = [np.array(boxes, float).reshape(-1, 5) for _, boxes in self.test]

    def seen(self, t):
        """without the classes that the first n images never show: the memory cannot name them, and they still count in the score"""
        shown = {b[0] for u in range(t + 1) for _, boxes in self.task_images(u)[0] for b in boxes}
        return [c for c in super().seen(t) if c in shown]


data.DataManager = HeldOut
run(dict(settings, batch_size=16, current_seed=0))
