"""The crop classifier with an adapted, anchored encoder (yolo/anchored_crop.py): python main_anchored_crop.py --config configs/yolo26n/<protocol>_anchored_crop.json"""
import os

from main_yolo import load_settings, run

if __name__ == '__main__':
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    if os.environ.get('MEMORY_GB'):
        import torch
        torch.cuda.set_per_process_memory_fraction(float(os.environ['MEMORY_GB']) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    from yolo import learners
    from yolo.anchored_crop import AnchoredCrop
    from yolo.protocol_scores import step_scores
    learners.LEARNERS['anchored_crop'] = AnchoredCrop
    learners.Plain.score = lambda self, predictions: step_scores(predictions, self.data, self.t)
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
