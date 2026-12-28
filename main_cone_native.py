"""The cone-native detector (yolo/cone_native.py) on any protocol: python main_cone_native.py --config configs/yolo26n/<protocol>_native.json"""
import os

from main_yolo import load_settings, run

if __name__ == '__main__':
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    from main_finetune import fix_optimizer
    fix_optimizer(settings['train'])
    if os.environ.get('MEMORY_GB'):
        import torch
        torch.cuda.set_per_process_memory_fraction(float(os.environ['MEMORY_GB']) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    from yolo import learners
    from yolo.cone_native import ConeNative
    from yolo.grid_cones import GridConeNative
    from yolo.protocol_scores import step_scores
    learners.LEARNERS.update(cone_native=ConeNative, grid_cones=GridConeNative)
    learners.Plain.score = lambda self, predictions: step_scores(predictions, self.data, self.t)
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
