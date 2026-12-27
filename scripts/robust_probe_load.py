import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel


def load(file):
    """a backbone to probe: yolo26n-cls.pt, a state dict of yolo/clutter.py (logs/ssl/...), or a detector"""
    if file.endswith('-cls.pt') or '/ssl/' in file:
        import os, re
        size = re.match(r'yolo26([nsmlx])', os.path.basename(file))
        m = DetectionModel(f'yolo26{size.group(1) if size else "n"}.yaml', nc=1, verbose=False)
        w = torch.load(file, map_location='cpu', weights_only=False)
        m.load(w) if file.endswith('-cls.pt') else m.load_state_dict(w['model'])
        return m.cuda().eval()
    return YOLO(file).model.float().cuda().eval()
