"""Entry point of the YOLO26 experiments: python main_yolo.py --config configs/yolo26n/robot_blocks_crop.json"""
import argparse
import json
import logging
import os
import sys
import time


def load_settings(argv=None):
    p = argparse.ArgumentParser(description='Continual object detection with YOLO26 and cone memories.')
    p.add_argument('--config', required=True, help='json file of settings')
    p.add_argument('--device', default='0', help='GPU index')
    p.add_argument('--seed', type=int, help='run this seed only')
    p.add_argument('--prefix', help='name of the run')
    p.add_argument('--data-path', help='overrides data_path of the config')
    p.add_argument('--init', help='overrides the initial weights of the config')
    p.add_argument('--epochs', type=int, help='epochs of every task (short test runs)')
    p.add_argument('--max-tasks', type=int, help='stop after n tasks (short test runs)')
    p.add_argument('--max-train', type=int, help='first n training images of every task (short test runs)')
    p.add_argument('--max-test', type=int, help='first n test images (short test runs)')
    cli = vars(p.parse_args(argv))
    with open(cli['config']) as f:
        args = json.load(f)
    if cli['seed'] is not None:
        args['seed'] = [cli['seed']]
    for k in ('prefix', 'data_path', 'init', 'epochs'):
        if cli[k] is not None:
            args[k] = cli[k]
    for k in ('device', 'max_tasks', 'max_train', 'max_test'):
        args[k] = cli[k]
    return args


def run(args):
    from utils.toolkit import seed_all
    from yolo.data import DataManager
    from yolo.learners import LEARNERS
    args['log_dir'] = os.path.join('logs', 'yolo26n', args['dataset'], args['split'], args['prefix'], f"seed{args['current_seed']}")
    os.makedirs(args['log_dir'], exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(filename)s] => %(message)s', force=True,
                        handlers=[logging.FileHandler(os.path.join(args['log_dir'], 'train.log')), logging.StreamHandler(sys.stdout)])
    seed_all(args['current_seed'])
    start, data = time.time(), DataManager(args)
    logging.info(f'{args}\nimages {data.n_images}, {len(data.classes)} classes, {data.nb_tasks} tasks')
    learner = LEARNERS[args['method']](args, data)
    out = dict(settings=args, classes=data.classes, tasks=data.tasks, images=data.n_images, steps=[])
    for t in range(min(data.nb_tasks, args['max_tasks'] or data.nb_tasks)):
        learner.incremental_train()
        out['steps'].append(learner.eval_task())
        logging.info(f'task {t + 1}: ' + ', '.join(f"{k} {v['mAP50']:.2f}" for k, v in out['steps'][-1].items()))
        out['minutes'] = round((time.time() - start) / 60, 1)
        with open(os.path.join(args['log_dir'], 'results.json'), 'w') as f:
            json.dump(out, f, indent=1)
        if t + 1 < data.nb_tasks:
            learner.after_task()


if __name__ == '__main__':
    settings = load_settings()
    if settings.get('train'):
        raise SystemExit("this entry point ignores 'train' (optimizer, learning rate): use main_finetune.py, main_same_size.py or main_cone_native.py")
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    for s in settings['seed']:
        run(dict(settings, current_seed=s))
