"""Is the head or are its stored cones the limit? The final head of a held-out-scene stream with its stored cones against cones written fresh from all tasks (diagnosis: needs old pictures).
python scripts/stale_check.py <cache dir> <saved> [<saved> ...]"""
import sys, numpy as np, torch
sys.path[:0] = ['.', 'scripts']
from cell_probe import CellHead
from cell_stream import features, part
from yolo.cone_native import ConeMemory
P = [torch.load(f'{sys.argv[1]}/all_{g}.pt', map_location='cpu', mmap=True) for g in ('1_2_3', '4_5_6', '7_8', '9_10')]; y, scene = (np.concatenate([p[k].numpy() for p in P]) for k in ('y', 'scene')); n = [len(p['y']) for p in P]
u = np.unique(scene); held = np.isin(scene, np.random.default_rng(0).permutation(u)[:len(u) // 5])
for file in sys.argv[2:]:
    q = torch.load(file, map_location='cpu', weights_only=False)[10]; D = q['settings']['dim']; h = CellHead(q['settings']['kind'], D).cuda(); h.load_state_dict(q['net']); f = torch.cat([features(h, p['cells'][0][:k]) for p, k in zip(P, n)]); tr, te = torch.from_numpy(~held), torch.from_numpy(held)
    old = ConeMemory(); old.__dict__.update(q['memory']); new = ConeMemory(); new.write(f[tr], y[~held]); cl = sorted(set(old.means) & set(new.means)); ok = np.isin(y[held], cl)
    mixed = {'stored cones': old, 'fresh cones': new}; a = ConeMemory(); a.__dict__.update(old.__dict__); a.scatter, a.counts = new.scatter * (sum(old.counts.values()) / sum(new.counts.values())), old.counts; mixed['stored cones, fresh spread'] = a
    b = ConeMemory(); b.__dict__.update(new.__dict__); b.scatter = old.scatter * (sum(new.counts.values()) / sum(old.counts.values())); mixed['fresh cones, stored spread'] = b
    for name, m in mixed.items():
        r = {k: np.log(part(m, s).probabilities(f[te][:, s], cl)['fused'] + 1e-12) for k, s in dict(head=slice(0, D), box=slice(D, None)).items()}; r['added'] = r['head'] + r['box']; print(file.split('/')[-1], f'{name:28s}', {k: round(100 * float((np.array(cl)[v.argmax(1)] == y[held])[ok].mean()), 1) for k, v in r.items()}, flush=True)
