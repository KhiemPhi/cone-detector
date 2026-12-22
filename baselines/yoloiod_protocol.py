"""YOLO-IOD (AAAI 2026, arXiv 2512.22973) on the task streams of this repository.

    ~/venvs/mmdet3/bin/python baselines/yoloiod_protocol.py --dataset core50 --split inc10 --device 0

Runs the training script, label scripts and configs of an unmodified clone of the release, for every task:
  task 1      YOLO-World-X labels everything else in the images by a general vocabulary, the names are clustered into up to 30 `unknown`
              classes (CPR); the detector is trained on known + unknown classes
  tasks 2...  1. labels of the previous detector (score > .1, IoU < .5 with given boxes) are added, weighted by their score
              2. a second teacher is trained on the new classes; 3. the detector is trained with both teachers (CAKD)
  every training first measures gradients for one epoch and then changes only the most important kernels (IKS)
Kept: YOLO-World-X weights, CLIP text embeddings as classifier, AdamW 2e-4, weight decay .05, augmentation, loss weights, mixed precision.
No image memory.

THE CLASS NAMES ARE THE CLASSIFIER. CORe50 and the instruments have names that differ by a number only (mobile_phone1, forceps_03), and the
objects of GraspClutter6D are called obj_000001 ...: the text embeddings hardly separate them, which is a limit of the method here.

Differences
  - one GPU, so far smaller batches than the released 4 x 16 / 4 x 12; fewer epochs (released 20); mosaic off in the second half, as released
  - the warm-up lasts 3 epochs as released, without the minimum of 1000 steps, which exceeds our short tasks
  - a batch without known objects no longer stops the first task (yoloiod_train.py)
  - labels of returning classes are used as given; a task without new classes has no second teacher
"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

p = common.parser('yoloiod', batch_size=6, epochs=12, first_epochs=12)
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--clusters', type=int, default=30)
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.device

import numpy as np
import torch
from PIL import Image

CLONE = os.path.join(common.CLONES, 'YOLO-IOD')
WEIGHTS = os.path.expanduser('~/research/checkpoints/yolo_world/x_stage1-62b674ad.pth')
PATHS = [CLONE, os.path.join(CLONE, 'third_party', 'mmyolo'), os.path.join(CLONE, 'script')]
sys.path[:0] = PATHS
import yolo_world  # noqa: registers
import cpr_unknown_pseudo_label as cpr
import pseudo_label_sc
from mmdet.apis import init_detector
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate


def write_json(file, items, rank, names):
    """COCO file; categories in the order of `names`, absolute image paths"""
    def size(path):
        with Image.open(path) as im:
            return im.size
    with ThreadPoolExecutor(16) as pool:
        sizes = list(pool.map(size, [path for path, _ in items]))
    images, annotations = [], []
    for i, ((path, boxes), (w, h)) in enumerate(zip(items, sizes)):
        images.append(dict(id=i, file_name=path, width=w, height=h))
        for c, x1, y1, x2, y2 in boxes:
            x1, y1, x2, y2 = (min(max(v, 0), 1) * s for v, s in zip((x1, y1, x2, y2), (w, h, w, h)))
            annotations.append(dict(id=len(annotations) + 1, image_id=i, category_id=rank[c] + 1, bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1),
                                    iscrowd=0, segmentation=[[x1, y1, x2, y1, x2, y2, x1, y2]]))
    with open(file, 'w') as f:
        json.dump(dict(images=images, annotations=annotations, categories=[dict(id=i + 1, name=n) for i, n in enumerate(names)]), f)


def write_config(kind, file, work, names, ann, epochs, n_images, load_from, **variables):
    """released config `kind` (task0, stage1, task1) with other classes, paths and lengths"""
    with open(os.path.join(CLONE, 'configs', '40_40', f'yolo_iod_coco_40_40_{kind}.py')) as f:
        s = f.read()
    texts = file.replace('.py', '_texts.json')
    with open(texts, 'w') as f:
        json.dump([[n] for n in names], f)

    def put(name, value):
        nonlocal s
        s, n = re.subn(rf'(?m)^{name} = .*$', lambda m: f'{name} = {value!r}', s)
        assert n == 1, (kind, name, n)
    for name, value in dict(num_classes=len(names), num_training_classes=len(names), max_epochs=epochs, close_mosaic_epochs=max(1, epochs // 2), base_lr=args.lr,
                            train_batch_size_per_gpu=args.batch_size, load_from=load_from, **variables).items():
        put(name, value)
    s = re.sub(r'(?ms)^classes = [\[(].*?[\])]$', lambda m: f'classes = {list(names)!r}', s, count=1)
    s = re.sub(r'(?m)^classes_val = .*$', '', s).replace('metainfo=dict(classes=classes_val)', 'metainfo=dict(classes=classes)')
    s = s.replace("'../../third_party/", f"'{CLONE}/third_party/")
    s = re.sub(r"'annotations/40\+40\(order\)/instances_train2017_part\w+\.json'", lambda m: repr(ann), s)
    s = re.sub(r"(class_text_path=)'[^']*'", lambda m: m.group(1) + repr(texts), s)
    s = re.sub(r"(importance_save_path=)'[^']*'", lambda m: m.group(1) + 'None', s)
    s = re.sub(r"(cls_unknown_weight_path=)'[^']*'", lambda m: m.group(1) + repr(ann.replace('.json', '_cluster_centers.pt')), s)
    s += f'''
val_dataloader = val_cfg = val_evaluator = test_dataloader = test_cfg = test_evaluator = None
work_dir = {work!r}
train_dataloader['num_workers'] = {args.num_workers}
default_hooks['checkpoint'] = dict(type='CheckpointHook', interval=max_epochs, max_keep_ckpts=1, save_best=None, save_optimizer=False, save_param_scheduler=False)
default_hooks['param_scheduler']['warmup_mim_iter'] = {min(1000, 3 * (n_images // args.batch_size))}
default_hooks['logger'] = dict(type='LoggerHook', interval=50)
randomness = dict(seed={args.seed})
'''
    with open(file, 'w') as f:
        f.write(s)
    return file


def fit(config, log):
    start, f = time.time(), args.memory_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory if args.memory_gb else 1
    # NCCL_*: the cloud image selects a network plugin for several machines, which fails here
    env = dict({k: v for k, v in os.environ.items() if not k.startswith('NCCL_')}, PYTHONPATH=':'.join(PATHS), MEMORY_FRACTION=str(f), RANK='0', LOCAL_RANK='0', WORLD_SIZE='1', MASTER_ADDR='127.0.0.1',
               MASTER_PORT=str(29600 + os.getpid() % 2000), PYTHONWARNINGS='ignore')
    torch.cuda.empty_cache()
    with open(log, 'w') as out:
        code = subprocess.run([sys.executable, os.path.join(common.ROOT, 'baselines', 'yoloiod_train.py'), os.path.join(CLONE, 'tools', 'train_gps.py'), config, '--launcher', 'pytorch', '--amp'], env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    with open(log) as out:
        text = out.read()
    if code:
        raise RuntimeError(f'training ended with {code}: {log}\n{text[-3000:]}')
    last = [line for line in text.splitlines() if 'Epoch(train)' in line][-1]
    logging.info(f"  {os.path.basename(config)[:-3]}: {(time.time() - start) / 60:.1f} min; {last[last.index('Epoch(train)'):][:300]}")


def main():
    out, data, order, rank = common.setup(args, 'yoloiod')
    names, run = [data.classes[c] for c in order], os.path.join(out, 'work')
    os.makedirs(os.path.join(run, 'data', 'texts'), exist_ok=True)
    os.makedirs(os.path.join(run, 'weights'), exist_ok=True)
    for a, b in ((os.path.join(CLONE, 'configs'), 'configs'), (os.path.join(CLONE, 'third_party'), 'third_party'), (WEIGHTS, 'weights/x_stage1-62b674ad.pth')):
        if not os.path.lexists(os.path.join(run, b)):
            os.symlink(a, os.path.join(run, b))
    with open(os.path.join(run, 'data', 'texts', 'unknown_class_texts.json'), 'w') as f:   # read by the label script, missing in the release
        json.dump([[c] for c in cpr.classes], f)
    c = Config.fromfile(os.path.join(CLONE, 'configs', 'baseline', 'yolo_world_v2_x.py')).test_dataloader.dataset   # looked up for its class names only
    for file, content in ((os.path.join(c.dataset.get('data_root', ''), c.dataset.ann_file), dict(images=[dict(id=0, file_name='-', width=64, height=64)], annotations=[], categories=[])), (c.class_text_path, [])):
        os.makedirs(os.path.dirname(os.path.join(run, file)), exist_ok=True)
        with open(os.path.join(run, file), 'w') as f:
            json.dump(content, f)
    os.chdir(run)                                                       # the label scripts use relative paths
    model_file, model_config = os.path.join(run, 'model.pth'), os.path.join(run, 'model.py')

    def keep(work, n_seen):
        """trained weights without the teachers, with a plain YOLO-World config, for testing, labelling and as the next teacher"""
        with open(os.path.join(work, 'last_checkpoint')) as f:
            weights = torch.load(f.read().strip(), map_location='cpu')['state_dict']
        torch.save(dict(state_dict={k: v for k, v in weights.items() if not k.startswith(('ori_model.', 'cur_model.'))},
                        meta=dict(dataset_meta=dict(classes=names[:n_seen]))), model_file)
        plain(n_seen)

    def plain(n_seen):
        write_config('stage1', model_config, run, names[:n_seen], 'unused.json', 2, args.batch_size, WEIGHTS)
        with open(model_config, 'a') as f:
            f.write(f"coco_val_dataset['dataset']['ann_file'] = {os.path.join(run, 'data/coco/annotations/instances_val2017.json')!r}\n"   # one empty entry
                    "coco_val_dataset['dataset']['filter_cfg'] = None\n"
                    "test_dataloader = dict(dataset=coco_val_dataset)\n"
                    "model['test_cfg'] = dict(score_thr=.001, max_per_img=100)\n")
        Config.fromfile(model_config)                                   # fails here rather than after the next training

    def detector():
        model = init_detector(model_config, None, device='cuda:0')
        model.load_state_dict(torch.load(model_file, map_location='cpu')['state_dict'], strict=True)
        return model.eval()

    def train(t, n_old, n_seen):
        items = data.task_images(t)[0]
        ann, work = os.path.join(run, f'task{t + 1}.json'), os.path.join(run, f'task{t + 1}')
        write_json(ann, items, rank, names[:n_seen])
        if not t:
            pseudo, merged, clustered = (ann.replace('.json', s) for s in ('_unknown.json', '_merged.json', '_clustered.json'))
            cpr.pseudo_unknown_label(ann, pseudo, '', .5)
            cpr.merge_coco_annotations(ann, pseudo, merged)
            with open(merged) as f:
                coco = json.load(f)
            found = {a['ori_cat_name'] for a in coco['annotations'] if 'ori_cat_name' in a}
            k = min(args.clusters, len(found))
            logging.info(f"  {sum('ori_cat_name' in a for a in coco['annotations'])} unknown boxes of {len(found)} names, {k} clusters")
            torch.cuda.empty_cache()
            if k:
                cpr.rewrite_coco_with_clusters(coco, *cpr.cluster_ori_categories(coco['annotations'], k), clustered)
                c = write_config('task0', work + '.py', work, names[:n_seen] + [f'unknown_{i}' for i in range(k)], clustered, args.first_epochs, len(items), WEIGHTS,
                                 num_known_cls=n_seen)
            else:
                c = write_config('stage1', work + '.py', work, names[:n_seen], ann, args.first_epochs, len(items), WEIGHTS)
            fit(c, work + '.log')
            return keep(work, n_seen)
        labelled, classes = ann.replace('.json', '_labelled.json'), os.path.join(run, 'classes.json')
        with open(classes, 'w') as f:
            json.dump([[n] for n in names[:n_old]], f)
        pseudo_label_sc.main(model_config, model_file, classes, ann, labelled, '', .1, .5)
        torch.cuda.empty_cache()
        with open(labelled) as f, open(ann) as g:
            logging.info(f"  {len(json.load(f)['annotations']) - len(json.load(g)['annotations'])} boxes of the previous detector added")
        teacher_config, teacher_file = model_config, model_file
        if n_seen > n_old:
            teacher = work + '_teacher'
            teacher_config = write_config('stage1', teacher + '.py', teacher, names[n_old:n_seen], ann, args.epochs, len(items), WEIGHTS)
            fit(teacher_config, teacher + '.log')
            with open(os.path.join(teacher, 'last_checkpoint')) as f:
                teacher_file = f.read().strip()
        c = write_config('task1', work + '.py', work, names[:n_seen], labelled, args.epochs, len(items), os.path.join(run, 'start.pth'), ori_num_classes=n_old)
        with open(c, 'a') as f:
            f.write(f"model['ori_setting'] = dict(config={model_config!r}, ckpt={model_file!r})\nmodel['cur_setting'] = dict(config={teacher_config!r}, ckpt={teacher_file!r})\n"
                    f"model['kd_cfg']['kd_new'] = {n_seen > n_old}\n")
        fit(c, work + '.log')
        keep(work, n_seen)
        for d in (work, work + '_teacher'):
            shutil.rmtree(d, ignore_errors=True)

    @torch.no_grad()
    def predict(n_seen):
        model, texts, found = detector(), [[n] for n in names[:n_seen]], []
        pipeline = Compose(Config.fromfile(model_config).test_pipeline)

        class Images(torch.utils.data.Dataset):
            def __len__(self):
                return len(data.test)

            def __getitem__(self, i):
                return pipeline(dict(img_path=data.test[i][0], img_id=i, texts=texts))
        for batch in torch.utils.data.DataLoader(Images(), 1, num_workers=args.num_workers, collate_fn=pseudo_collate):
            for r in model.test_step(batch):
                (h, w), v = r.ori_shape, r.pred_instances
                found.append(np.c_[order[v.labels.cpu().numpy()], (v.bboxes.cpu().numpy() / [w, h, w, h]).clip(0, 1), v.scores.cpu().numpy()])
        del model
        torch.cuda.empty_cache()
        return found

    def load(s, t):
        torch.save(dict(state_dict=s, meta=dict(dataset_meta=dict(classes=names[:len(data.seen(t - 1))]))), model_file)
        plain(len(data.seen(t - 1)))
    common.run(args, out, data, train, predict, lambda: torch.load(model_file, map_location='cpu')['state_dict'], load)


if __name__ == '__main__':
    main()
