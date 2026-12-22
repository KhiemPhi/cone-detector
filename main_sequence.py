"""main_yolo.py for a stream with one dataset per task: python main_sequence.py --config configs/yolo26n/seq_hand_core50_gc6d_crop.json

Same training; every score also gets
  seen_datasets  mAP50 on the test images of the datasets trained on so far (the plain mAP50 always uses all test images, and shared classes
                 are in the test images of a dataset that comes later)
  by_dataset     mAP50 on the test images of one dataset, over its classes seen so far; all seen classes compete
"""
import os
import re

from main_yolo import load_settings, run

ORDER = ['hand', 'core50', 'gc6d']


def add_dataset_scores():
    from yolo import learners
    plain = learners.Plain.score

    def score(self, predictions):
        out, truth = plain(self, predictions), self.data.ground_truth
        origin = [re.search(r'__color_([a-z0-9]+)_', os.path.basename(p)).group(1) for p, _ in self.data.test]
        seen = set(self.data.seen(self.t))

        def on(datasets):
            k = [i for i, o in enumerate(origin) if o in datasets]
            classes = sorted({int(c) for i in k for c in truth[i][:, 0]} & seen)
            return learners.score([predictions[i] for i in k], [truth[i] for i in k], [classes])['mAP50'] if classes else None
        out['seen_datasets'] = on(ORDER if self.data.nb_tasks == 1 else ORDER[:self.t + 1])   # one task: joint training
        out['by_dataset'] = {d: on([d]) for d in ORDER}
        return out
    learners.Plain.score = score


if __name__ == '__main__':
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    add_dataset_scores()
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
