"""Entry point: python main.py --config configs/voc_5-5.json"""
import argparse
import json

# name of the ablation -> settings it changes
ABLATIONS = {
    'no_projection': dict(projection=False),
    'no_pseudo_labels': dict(pseudo_labels=False),
    'no_cone_replay': dict(cone_replay=False),
    'no_feature_hold': dict(feature_hold=False),
    'no_decorrelation': dict(decorrelation=0.),
    'no_focus': dict(focus=False),
    'finetune': dict(projection=False, pseudo_labels=False, cone_replay=False, feature_hold=False, decorrelation=0., class_memory=False),
}


def setup_parser():
    p = argparse.ArgumentParser(description='Continual object detection with conic-hull class memories.')
    p.add_argument('--config', required=True, help='json file of settings')
    p.add_argument('--device', default='0', help='GPU index')
    p.add_argument('--seed', type=int, help='run this seed only')
    p.add_argument('--prefix', help='name of the run; results go to logs/<dataset>/<split>/<prefix>/seed<k>')
    p.add_argument('--data-path', help='overrides data_path of the config')
    p.add_argument('--ablation', choices=sorted(ABLATIONS), help='leave one component out (or plain fine-tuning)')
    p.add_argument('--first-task', help='checkpoint of the first task, shared between runs')
    p.add_argument('--save', action='store_true', help='keep the detector after every task; an interrupted run then resumes')
    p.add_argument('--epochs', type=int, help='epochs of every task (short test runs)')
    p.add_argument('--min-iterations', type=int, help='lower bound on the iterations of a task (short test runs)')
    p.add_argument('--max-train', type=int, help='first n training images of every task (short test runs)')
    p.add_argument('--max-test', type=int, help='first n test images (short test runs)')
    return p


def load_settings(argv=None):
    cli = vars(setup_parser().parse_args(argv))
    with open(cli['config']) as f:
        args = json.load(f)
    if cli['ablation']:
        args.update(ABLATIONS[cli['ablation']])
        args['prefix'] = cli['ablation']
    if cli['epochs'] is not None:
        args['epochs_later'] = cli['epochs']
    if cli['seed'] is not None:
        args['seed'] = [cli['seed']]
    for k in ('prefix', 'data_path', 'epochs', 'min_iterations'):
        if cli[k] is not None:
            args[k] = cli[k]
    for k in ('device', 'ablation', 'first_task', 'save', 'max_train', 'max_test'):
        args[k] = cli[k]
    return args


if __name__ == '__main__':
    import os
    settings = load_settings()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['device'])   # before torch is imported
    from trainer import train
    train(settings)
