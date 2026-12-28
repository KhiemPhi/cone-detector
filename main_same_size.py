"""Fine-tuning, distillation and replay on the same YOLO26n (yolo/same_size.py), with our optimizer and our scores:
python main_same_size.py --config configs/yolo26n/<dataset>_same_<distill|replay1|replay10>.json"""
import os

from main_yolo import load_settings, run

if __name__ == '__main__':
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    from main_finetune import fix_optimizer
    fix_optimizer(settings['train'])
    from yolo import learners
    from yolo.protocol_scores import step_scores
    from yolo.same_size import Distill, Replay
    from ultralytics.engine.trainer import BaseTrainer
    setup = BaseTrainer._setup_train

    def strict(self, *a, **k):
        setup(self, *a, **k)
        self.add_callback('on_train_epoch_start', lambda t: setattr(t, '_oom_retries', 3))   # out of memory stops the run: ultralytics would halve the batch and go on
    BaseTrainer._setup_train = strict
    learners.LEARNERS.update(distill=Distill, replay=Replay)
    learners.Plain.score = lambda self, predictions: step_scores(predictions, self.data, self.t)
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
