"""Ours, fine-tuning and joint training on any protocol: python main_protocol.py --config configs/yolo26n/<protocol>_<method>.json

main_yolo.py with the scores of yolo/protocol_scores.py and, if the config has an entry "train", a fixed optimizer (main_finetune.py).
"""
import os

from main_yolo import load_settings, run

if __name__ == '__main__':
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    if settings.get('train'):
        from main_finetune import fix_optimizer
        fix_optimizer(settings['train'])
    from yolo import learners
    from yolo.protocol_scores import step_scores
    learners.Plain.score = lambda self, predictions: step_scores(predictions, self.data, self.t)
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
