"""main_yolo.py / main_sequence.py with a fixed optimizer: python main_finetune.py --config configs/yolo26n/gc6d_inc10_finetune_lr002.json

ultralytics' optimizer=auto sets the AdamW learning rate to .01 / (4 + number of classes): .002 for the class-agnostic detector of the crop
classifier, but .00005 for a detector with 200 classes. The entry "train" of the config is passed to YOLO.train instead.
"""
import os

from main_yolo import load_settings, run


def fix_optimizer(options):
    from yolo import detector

    class FixedOptimizer(detector.YOLO):
        def train(self, **k):
            return super().train(**k, **options)
    detector.YOLO = FixedOptimizer


if __name__ == '__main__':
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    fix_optimizer(settings['train'])
    if os.environ.get('MEMORY_GB'):                                # limit, to share a GPU with another run
        import torch
        torch.cuda.set_per_process_memory_fraction(float(os.environ['MEMORY_GB']) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    if settings['dataset'] == 'sequence':
        from main_sequence import add_dataset_scores
        add_dataset_scores()
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
