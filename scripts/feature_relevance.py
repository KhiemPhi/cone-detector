"""Which of the frozen ViT's 768 dimensions / directions separate classes, and does that carry over between tasks and datasets?

    python scripts/feature_relevance.py [gpu]  ->  logs/relevance/features.json     (cached features of cache_crop_features.py, cache_stream_features.py)
Everything is chosen and fitted on training boxes; numbers are accuracies on test boxes (labelled boxes, mean over classes, %).
Fisher ratio of a dimension = variance of the class means / mean variance within a class.
"""
import json
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from scripts.build_sequence_protocol import HAND
from yolo.data import DataManager

torch.cuda.set_per_process_memory_fraction(.18)
SETS, SHRINK, SIZES = ['hand', 'core50', 'gc6d', 'instrument28'], .3, [16, 32, 64, 128, 256, 512]
out, rng = {}, np.random.default_rng(0)


class Set:
    def __init__(self, name):
        c = torch.load(f'logs/novelty/cache/{name}.pt', map_location='cpu', weights_only=False)
        self.name, self.tasks = name, c['tasks']
        self.x, self.tx = (F.normalize(c[k].cuda().double(), dim=1) for k in ('x', 'test_x'))
        self.y, self.task, self.ty = c['y'][:, 0].cuda(), c['y'][:, 1].cuda(), c['test_y'][:, 0].cuda()


def stats(x, y):
    """classes, counts, means, within-class scatter"""
    classes, i, n = y.unique(return_inverse=True, return_counts=True)
    m = torch.zeros(len(classes), x.shape[1], dtype=x.dtype, device=x.device).index_add_(0, i, x) / n[:, None]
    S = torch.zeros(x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    for k in range(0, len(x), 20000):                             # in parts, to save memory
        r = x[k:k + 20000] - m[i[k:k + 20000]]
        S += r.T @ r
    return classes, n, m, S


def fisher(x, y):
    _, n, m, S = stats(x, y)
    return m.var(0) / (S.diagonal() / (n.sum() - len(n)))


def lda(classes, m, S, q):
    """S: within-class covariance; as the mean readout of yolo/crop_memory.py"""
    P = torch.linalg.inv((1 - SHRINK) * S + SHRINK * S.trace() / len(S) * torch.eye(len(S), dtype=S.dtype, device=S.device))
    w = m @ P
    return classes[(q @ w.T - .5 * (w * m).sum(1)).argmax(1)]


def accuracy(p, y, classes=None):
    c = y.unique() if classes is None else classes
    return round(100 * float(torch.stack([(p[y == k] == k).double().mean() for k in c if (y == k).any()]).mean()), 2)


def fit_test(s, B=None, keep=None):
    """accuracy on the test boxes of s after the projection B or with the dimensions `keep`"""
    f = (lambda v: v @ B) if B is not None else (lambda v: v[:, keep]) if keep is not None else (lambda v: v)
    c, n, m, S = stats(f(s.x), s.y)
    return accuracy(lda(c, m, S / n.sum(), f(s.tx)), s.ty, c)


D = {n: Set(n) for n in SETS}
out['full'] = {n: fit_test(s) for n, s in D.items()}
out['classes'] = {n: len(s.y.unique()) for n, s in D.items()}
print('all dimensions', out['full'], flush=True)

# 1. single dimensions: agreement of the Fisher ratios, and how far two halves of the same classes agree
fr = {n: fisher(s.x, s.y) for n, s in D.items()}
rank = lambda a, b: float(spearmanr(a.cpu().numpy(), b.cpu().numpy())[0])
out['rank_agreement'] = {a: {b: round(rank(fr[a], fr[b]), 3) for b in SETS} for a in SETS}
def halves(s):
    v = []
    for _ in range(10):
        c = s.y.unique()[torch.from_numpy(rng.permutation(len(s.y.unique()))).cuda()]
        h = [torch.isin(s.y, part) for part in c.chunk(2)]
        v.append(rank(fisher(s.x[h[0]], s.y[h[0]]), fisher(s.x[h[1]], s.y[h[1]])))
    return round(float(np.mean(v)), 3)
out['rank_agreement_two_halves_of_the_classes'] = {n: halves(s) for n, s in D.items()}
f = torch.stack([fr[n].argsort().argsort().double() / 767 for n in SETS])
out['dimensions'] = dict(best_quarter_everywhere=int((f > .75).all(0).sum()), worst_quarter_everywhere=int((f < .25).all(0).sum()),
                         expected_by_chance=3, best_in_one_worst_in_another=int(((f > .75).any(0) & (f < .25).any(0)).sum()),
                         fisher_quantiles={n: [round(float(v), 3) for v in fr[n].quantile(torch.tensor([.05, .5, .95], device='cuda', dtype=torch.double))] for n in SETS},
                         best_everywhere=torch.where((f > .75).all(0))[0].tolist(), worst_everywhere=torch.where((f < .25).all(0))[0].tolist())
print(json.dumps({k: out[k] for k in ('rank_agreement', 'rank_agreement_two_halves_of_the_classes')}), flush=True)

# 2. keep only m dimensions, chosen on another dataset
out['keep_dimensions'] = {}
for t in SETS:
    r = out['keep_dimensions'][t] = {}
    for m in SIZES:
        r[m] = {f'chosen_on_{a}': fit_test(D[t], keep=fr[a].topk(m).indices) for a in SETS}
        r[m]['worst_on_itself'] = fit_test(D[t], keep=fr[t].topk(m, largest=False).indices)
        r[m]['random'] = round(float(np.mean([fit_test(D[t], keep=torch.from_numpy(rng.permutation(768)[:m]).cuda()) for _ in range(5)])), 2)
    print('keep', t, r[64], flush=True)


# 3. directions instead of dimensions: the k best discriminant directions of a source, orthonormal
def directions(x, y):
    c, n, m, S = stats(x, y)
    S = S / n.sum()
    e, V = torch.linalg.eigh((1 - SHRINK) * S + SHRINK * S.trace() / 768 * torch.eye(768, dtype=S.dtype, device=S.device))
    W = V * e.rsqrt()                                             # whitening
    _, sv, U = torch.linalg.svd((m - m.mean(0)) @ W, full_matrices=False)
    return W @ U.T, sv


def basis(A, k):
    return torch.linalg.qr(A[:, :k]).Q


dirs = {n: directions(s.x, s.y) for n, s in D.items()}
pca = {n: torch.linalg.eigh(torch.cov(s.x.T)).eigenvectors.flip(1) for n, s in D.items()}
out['keep_directions'] = {}
for t in SETS:
    r = out['keep_directions'][t] = {}
    for k in (8, 13, 27, 49, 128):
        r[k] = {f'discriminant_{a}': fit_test(D[t], B=basis(dirs[a][0], k)) for a in SETS if dirs[a][0].shape[1] >= k and len(D[a].y.unique()) > k}
        r[k].update({f'pca_{a}': fit_test(D[t], B=pca[a][:, :k]) for a in SETS})
        r[k]['random'] = round(float(np.mean([fit_test(D[t], B=torch.linalg.qr(torch.from_numpy(rng.normal(size=(768, k))).cuda()).Q) for _ in range(5)])), 2)
    print('directions', t, r[13], flush=True)

# 4. is the "noise" of one dataset that of another? class means of the target, within-class covariance from elsewhere
cov = {n: (lambda c, n_, m, S: (c, n_, m, S))(*stats(s.x, s.y)) for n, s in D.items()}
out['covariance_from'] = {}
for t in SETS:
    c, _, m, _ = cov[t]
    r = out['covariance_from'][t] = {a: accuracy(lda(c, m, cov[a][3] / cov[a][1].sum(), D[t].tx), D[t].ty, c) for a in SETS}
    r['pooled_by_boxes'] = accuracy(lda(c, m, sum(cov[a][3] for a in SETS) / sum(cov[a][1].sum() for a in SETS), D[t].tx), D[t].ty, c)
    r['pooled_datasets_equal'] = accuracy(lda(c, m, sum(cov[a][3] / cov[a][1].sum() for a in SETS) / len(SETS), D[t].tx), D[t].ty, c)
    r['none'] = accuracy(lda(c, m, torch.eye(768, dtype=torch.double, device='cuda'), D[t].tx), D[t].ty, c)
    print('covariance', t, r, flush=True)

# 5. the three-dataset stream: labelled boxes, all classes seen so far compete, pooled covariance as in yolo/crop_memory.py
gc = DataManager(dict(dataset='gc6d', split='inc10', data_path='data/yolo_protocols/gc6d_inc10')).classes
shared = {f'obj_{o:06d}': i for i, (_, objects) in enumerate(HAND.values()) for o in objects}
to = dict(hand=torch.arange(14).cuda(), core50=14 + torch.arange(50).cuda(), gc6d=torch.tensor([shared.get(n, 64 + i) for i, n in enumerate(gc)]).cuda())
seq = SETS[:3]
joint = {n: (D[n].x, to[n][D[n].y]) for n in seq}
out['stream'] = {}
for t in range(1, 4):
    parts = [stats(*joint[n]) for n in seq[:t]]
    x, y = (torch.cat([joint[a][i].cpu() for a in seq[:t]]) for i in (0, 1))
    torch.cuda.empty_cache()
    c, n, m, S = (v.cuda() for v in stats(x, y))
    covs = dict(pooled_by_boxes=S / n.sum(), datasets_equal=sum(p[3] / p[1].sum() for p in parts) / t, latest_dataset_only=parts[-1][3] / parts[-1][1].sum(), first_dataset_only=parts[0][3] / parts[0][1].sum())
    out['stream'][t] = {}
    for name, C in covs.items():
        r = {}
        for a in seq[:t]:
            p, y = lda(c, m, C, D[a].tx), to[a][D[a].ty]
            own = joint[a][1].unique()
            r[a] = accuracy(p, y, own)
            r[a + '_wrong_dataset'] = round(100 * float((~torch.isin(p, own)).double().mean()), 2)
        out['stream'][t][name] = r
    print('stream', t, json.dumps(out['stream'][t]), flush=True)

# 6. tasks inside one dataset: dimensions, covariance and class means of early and late tasks
out['tasks'] = {}
for name in ('core50', 'gc6d', 'instrument28'):
    s, r = D[name], {}
    T = len(s.tasks)
    ft = [fisher(s.x[s.task == t], s.y[s.task == t]) for t in range(T)]
    A = np.array([[rank(a, b) for b in ft] for a in ft])
    r['rank_agreement_by_distance'] = {d: round(float(np.diag(A, d).mean()), 3) for d in range(1, T)}
    r['keep_64_dimensions_chosen_on_task'] = {t + 1: fit_test(s, keep=ft[t].topk(64).indices) for t in range(T)}
    r['keep_64_dimensions_chosen_on_all'] = fit_test(s, keep=fr[name].topk(64).indices)
    c, n, m, S = stats(s.x, s.y)
    r['covariance_of_task'] = {}
    for t in range(T):
        _, nt, _, St = stats(s.x[s.task == t], s.y[s.task == t])
        r['covariance_of_task'][t + 1] = accuracy(lda(c, m, St / nt.sum(), s.tx), s.ty, c)
    r['covariance_all'] = accuracy(lda(c, m, S / n.sum(), s.tx), s.ty, c)
    if name != 'instrument28':                                    # classes return here: how good are old class means alone?
        first, last, many = m.clone(), m.clone(), []
        for i, k in enumerate(c):
            t = s.task[s.y == k].unique()
            first[i], last[i] = (s.x[(s.y == k) & (s.task == u)].mean(0) for u in (t.min(), t.max()))
            many.append(len(t) > 1)
        many = c[torch.tensor(many).cuda()]
        C = S / n.sum()
        r['class_means'] = dict(returning_classes=len(many), **{k: accuracy(lda(c, v, C, s.tx), s.ty, many) for k, v in (('first_visit_only', first), ('latest_visit_only', last), ('all_visits', m))},
                                cosine_first_latest=round(float(F.cosine_similarity(first, last)[torch.isin(c, many)].mean()), 3),
                                cosine_to_nearest_other_class=round(float((F.normalize(m, dim=1) @ F.normalize(m, dim=1).T - 2 * torch.eye(len(m), device='cuda')).max(1).values.mean()), 3))
    out['tasks'][name] = r
    print('tasks', name, json.dumps(r), flush=True)
with open('logs/relevance/features.json', 'w') as f:
    json.dump(out, f, indent=1)
