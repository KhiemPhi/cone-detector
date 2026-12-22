"""Frozen settings (best development mean over both datasets) on the test images, all 7 tasks after which classes are still to come.
Differences to the cone: paired bootstrap over scenes (GC6D) or clips (CORe50: session x object)."""
import json, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from scripts.cone_lab import DEV, Stream, Summary, auroc, background, caught, distances
torch.cuda.set_per_process_memory_fraction(.3)
name = sys.argv[1]
O = dict(beta=.75, gap=0., base_shrink=.15)
S = {'cone (new)': (('cone', 32), dict(shrink=.3, hull=False, centre=False), dict(O, soft=.5)),
     'linear subspace': (('linear', 8), dict(shrink=.3), dict(O, soft=.5)),
     'affine subspace': (('subspace', 16), dict(shrink=.3), dict(O, soft=.5)),
     'k-means': (('kmeans', 1), dict(shrink=.3), dict(O, soft=0., gap=.25)),
     'k-means, 8 centres': (('kmeans', 8), dict(shrink=.3), dict(O, soft=.5, gap=.25)),
     'multi-prototype': (('mixture', 8), dict(shrink=.3), dict(O, soft=.7, gap=.25)),
     'current rays': (('kmeans', 8), dict(shrink=.3), dict(beta=1., soft=0., gap=0., base_shrink=.3)),
     'cone = linear vectors (8)': (('cone', 8), dict(shrink=.3, hull=False, centre=False), dict(O, soft=.5))}
stream = Stream(name, None, queries=10**9)
raw = torch.load(f'logs/novelty/cache/{name}.pt')['test_y']
raw = raw[torch.from_numpy(np.random.default_rng(0).permutation(len(raw)))]        # the order of Stream.q
assert (raw[:, 0].to(DEV) == stream.qy).all()
cluster = raw[:, 2] * 1000 + (raw[:, 0] if name == 'core50' else 0)
_, cluster = cluster.unique(return_inverse=True)
members = [torch.where(cluster == c)[0] for c in range(int(cluster.max()) + 1)]
scores, rows = {}, {}
for m, (build, read, rule) in S.items():
    found, scores[m], rows[m] = stream.summaries(stream.steps, *build), [], []
    for t in stream.steps:
        classes = stream.seen[t]
        one = Summary('kmeans', 1)
        one.store = {c: (stream.means[t][0][c][None].float(), torch.ones(1, device=DEV)) for c in classes}
        D = (1 - rule['soft']) * distances(found[t], stream.shared[t], stream.q, classes, **read) + rule['soft'] * distances(one, stream.shared[t], stream.q, classes, shrink=read['shrink'])
        two, arg = D.topk(2, 1, largest=False)
        s = two[:, 0] - rule['beta'] * background(stream.shared[t], stream.q, rule['base_shrink']) - rule['gap'] * (two[:, 1] - two[:, 0])
        names = torch.tensor(classes, device=DEV)
        new = ~torch.isin(stream.qy, names)
        scores[m].append((s, new))
        rows[m].append([auroc(s, new), caught(s, new), float((names[arg[:, 0]] == stream.qy)[~new].double().mean()) * 100])
rng, boot = np.random.default_rng(1), {m: [] for m in S}
for _ in range(500):
    i = torch.cat([members[c] for c in rng.integers(0, len(members), len(members))]).to(DEV)
    for m in S:
        boot[m].append(np.mean([auroc(s[i], n[i]) for s, n in scores[m] if n[i].any() and not n[i].all()]))
print(name, len(stream.q), 'test boxes,', len(members), 'clusters')
out = {}
for m in S:
    d = np.array(boot['cone (new)']) - np.array(boot[m])
    out[m] = dict(mean=np.mean(rows[m], 0).round(2).tolist(), per_task=np.round(rows[m], 1).tolist(), cone_minus=np.quantile(d, [.5, .025, .975]).round(2).tolist())
    print(f"{m:27s} AUROC/caught/named {out[m]['mean']}  cone ahead by {out[m]['cone_minus']}  per task {[r[0] for r in out[m]['per_task']]}")
json.dump(out, open(f'logs/novelty/test_{name}.json', 'w'), indent=1)
