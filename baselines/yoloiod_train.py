"""Started by yoloiod_protocol.py: runs tools/train_gps.py of the YOLO-IOD clone (first argument) with four adjustments."""
import os
import runpy
import sys

import numpy as np
import torch

fraction = float(os.environ['MEMORY_FRACTION'])
if fraction < 1:
    torch.cuda.set_per_process_memory_fraction(fraction)

import mmyolo.utils
from yolo_world.models.dense_heads.yolo_world_head_unknown import YOLOWorldUnHead

mmyolo.utils.is_metainfo_lower = lambda c: None   # a check of the test settings, which are removed in our configs


def loss_by_feat(self, cls_known, cls_unknown, bbox_preds, bbox_dist_preds, gt, metas, ignore=None):
    """as released, but a batch without known objects gives an empty tensor instead of an error, as the release does for unknown objects"""
    unknown = gt[:, 1] >= self.known_cls_num
    shifted = gt[unknown].clone()
    shifted[:, 1] -= self.known_cls_num
    loss = self.loss_by_feat_single(cls_known, bbox_preds, bbox_dist_preds, gt[~unknown], metas, ignore, self.known_cls_num)
    other = self.loss_by_feat_single(cls_unknown, bbox_preds, bbox_dist_preds, shifted, metas, ignore, self.num_classes - self.known_cls_num)
    for k, weight in (('loss_cls', .4), ('loss_bbox', .2), ('loss_dfl', .2)):
        loss[k + '_unknown'] = other[k] * weight
    return loss


YOLOWorldUnHead.loss_by_feat = loss_by_feat

with open(sys.argv[2]) as f:
    weighted = 'YOLOv5CocoScoreDataset' in f.read()
if weighted:   # an image without boxes gets an empty list of box weights: without it the mosaic loses the weights of its other images
    from mmyolo.datasets.transforms.transforms import LoadAnnotations
    load_labels = LoadAnnotations._load_labels

    def _load_labels(self, results):
        load_labels(self, results)
        if not len(results['gt_bboxes_labels']):
            results['gt_bboxes_scores'] = np.zeros(0, np.float32)

    LoadAnnotations._load_labels = _load_labels
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
