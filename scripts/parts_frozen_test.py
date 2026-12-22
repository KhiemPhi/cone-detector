"""If nothing is pushed apart after task 1: detector and parts of task 1 describe everything, the classes of task 2 are only written.
python scripts/parts_frozen_test.py <run dir>      (uses the functions of parts_diagnose.py; CPU)"""
import sys, runpy
run = sys.argv[1]
sys.argv = ['x', run, '1']
d = runpy.run_path('scripts/parts_diagnose.py')
np, T = d['np'], 2
data, old, pold, feats, pick, memory, test, ytest = d['data'], d['now'], d['pnow'], d['feats'], d['pick'], d['memory'], d['test'], d['ytest']
m = memory(1)
it, y = pick(data.task_images(1)[0], 300)
m.write(feats(old, pold, it)[0], y)
seen = data.seen(1)
k = np.isin(ytest, seen)
g = d['f']
for key in ('fused', 'mean'):
    out = []
    for own in (False, True):
        r = []
        for t in range(2):
            cl = data.tasks[t]
            kk = np.isin(ytest, cl)
            among = cl if own else seen
            p = np.array(among)[m.probabilities(g[kk], among)[key].argmax(1)]
            r.append(round(100 * float(np.mean([(p == ytest[kk])[ytest[kk] == c].mean() for c in cl if (ytest == c).any()])), 1))
        out.append(r)
    print(key, 'detector of task 1 for both tasks: all seen', out[0], ' own task', out[1])
