"""Per layer: do moved cones still name old classes? CPU.  python scripts/native_layers_test.py <run dir> <T>"""
import os, sys
exec(open('scripts/native_diagnose.py').read().split("test, ytest = pick")[0].replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", "'.'"))
test, ytest = pick(data.test, 500)
now = net(T)
ftest, seen = feats(now, test), data.seen(T - 1)
k = np.isin(ytest, seen)
re = cn.ConeMemory()
for t in range(T):
    it, y = pick(data.task_images(t)[0], 300)
    re.write(feats(now, it), y)
def part(m, a, b):
    p = cn.ConeMemory()
    p.means, p.rays = {c: v[a:b] for c, v in m.means.items()}, {c: v[:, a:b] for c, v in m.rays.items()}
    p.counts, p.weights, p.scatter = m.counts, m.weights, m.scatter[a:b, a:b]
    return p
print('classes of tasks', list(range(1, T + 1)))
for name, a, b in (('layer 4', 0, 128), ('layer 6', 128, 256), ('layer 8', 256, 512), ('layer 9', 512, 768), ('layers 4+6', 0, 256), ('all', 0, 768)):
    print(f'{name:<11} moved', accuracy(part(memory(T), a, b), ftest[k][:, a:b], ytest[k], seen)['fused'], ' rebuilt', accuracy(part(re, a, b), ftest[k][:, a:b], ytest[k], seen)['fused'], flush=True)
