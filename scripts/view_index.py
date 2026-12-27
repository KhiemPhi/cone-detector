"""For every cached box (scripts/cell_cache.py): picture, camera, position of the object, share of it that is visible.   python scripts/view_index.py <cache dir>  ->  <cache dir>/views.pt"""
import sys, os, re, json, numpy as np, torch
from PIL import Image
sys.path[:0] = ['.', 'scripts']
from cell_cache import some
from yolo.data import DataManager
ROOT = os.path.expanduser('~/research/datasets/graspclutter6d/scenes'); store = {}
def scene(s):
    if s not in store: store[s] = [json.load(open(f'{ROOT}/{s}/{f}.json')) for f in ('scene_camera', 'scene_gt', 'scene_gt_info')]
    return store[s]
def rows(items):
    """per box: scene, picture, row of the object in the scene's list, visible share, object centre in the camera (mm), camera R (9) and t (3), box (4)"""
    out, bad = [], []
    for p, boxes in items:
        s, k = re.search(r'color_(\d+)_(\d+)', os.path.basename(p)).groups(); cam, gt, info = (v[str(int(k))] for v in scene(s)); W, H = Image.open(f'{ROOT}/{s}/rgb/{k}.png').size
        b = np.array([v['bbox_obj'] for v in info], float); b = np.c_[b[:, :2], b[:, :2] + b[:, 2:]].clip(0) / [W, H, W, H]; b = b.clip(0, 1)
        for v in boxes:
            e = np.abs(b - np.array(v[1:])).max(1); i = int(e.argmin()); bad.append(e[i])
            out.append([int(s), int(k), i, info[i]['visib_fract'], *gt[i]['cam_t_m2c'], *cam['cam_R_w2c'], *cam['cam_t_w2c'], *v[1:], v[0], gt[i]['obj_id']])
    return np.array(out, float), np.array(bad)
if __name__ == '__main__':
    d = DataManager(dict(data_path='data/yolo_protocols/gc6d_inc10', dataset='gc6d', split='inc10')); where = sys.argv[1]; out = {}
    want = {f't{t}': (900, [t - 1]) for t in range(1, 11)}; want.update({f'all_{g}': (500, [int(v) - 1 for v in g.split('_')]) for g in ('1_2_3', '4_5_6', '7_8', '9_10')}); want['at4'] = (250, [0, 1, 2, 3])
    for name, (n, tasks) in want.items():
        r, bad = rows(sum([some(d.task_images(t)[0], n, t) for t in tasks], [])); y = torch.load(f'{where}/{name}.pt', map_location='cpu', mmap=True)['y'].numpy(); assert (r[:, 23] == y).all(); out[name] = torch.from_numpy(r)
        print(name, len(r), 'box mismatch (share of picture) median %.4f, 99 %% %.4f' % (np.median(bad), np.quantile(bad, .99)))
    r = out['t1'].numpy(); print('visible share quantiles', np.quantile(r[:, 3], [.05, .1, .25, .5, .75]).round(2)); R, t, c = r[:, 7:16].reshape(-1, 3, 3), r[:, 16:19], r[:, 4:7]
    w = np.einsum('nji,nj->ni', R, c - t); key = r[:, 0] * 1000 + r[:, 2]; print('the same object placed in the room from different pictures: spread (mm)', np.median([w[key == q].std(0).max() for q in np.unique(key)[:300] if (key == q).sum() > 1]), 'camera-frame spread', np.median([c[key == q].std(0).max() for q in np.unique(key)[:300] if (key == q).sum() > 1]))
    m = {}; [m.setdefault(a, set()).add(b) for a, b in r[:, [23, 24]].astype(int)]; print('classes matched to more than one object id:', sum(len(v) > 1 for v in m.values()), 'of', len(m))
    torch.save(out, f'{where}/views.pt')
