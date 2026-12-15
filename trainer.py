import copy
import json
import logging
import os
import sys
import time

from methods.conic_hull import ConicHullDetector
from utils.data import DataManager
from utils.toolkit import seed_all


def train(args):
    for seed in args['seed']:
        _train(dict(copy.deepcopy(args), seed=seed))


def _train(args):
    args['log_dir'] = os.path.join('logs', args['dataset'], args['split'], args['prefix'], f"seed{args['seed']}")
    os.makedirs(args['log_dir'], exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(filename)s] => %(message)s', force=True,
                        handlers=[logging.FileHandler(os.path.join(args['log_dir'], 'train.log')), logging.StreamHandler(sys.stdout)])
    for k, v in args.items():
        logging.info(f'{k}: {v}')
    seed_all(args['seed'])
    start = time.time()
    data = DataManager(args)
    learner = ConicHullDetector(args, data)
    out = dict(settings=args, tasks=data.tasks, steps=[])
    for _ in range(data.nb_tasks):
        learner.incremental_train()
        out['steps'].append(learner.eval_task())
        learner.after_task()
        out['minutes'] = round((time.time() - start) / 60, 1)
        with open(os.path.join(args['log_dir'], 'results.json'), 'w') as f:
            json.dump(out, f, indent=1)
    last = out['steps'][-1]
    logging.info(f"final mAP50: detector {last['detector']['mAP50']:.2f}"
                 + (f", with class memory {last['memory']['mAP50']:.2f}" if 'memory' in last else ''))
