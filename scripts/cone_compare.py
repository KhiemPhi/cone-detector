"""best settings per method over several sweep files: cone_compare.py folds run [run ...]   e.g. 0,2 dev4 dev4b"""
import json,os,sys,numpy as np
folds,runs=sys.argv[1].split(','),sys.argv[2:]
norm=lambda k:json.dumps({a:b for a,b in json.loads(k).items() if a!='ridge'},sort_keys=True)
def column(d):
    R=[]
    for f in folds:
        r={}
        for n in runs:
            p=f'logs/novelty/{n}_{d}_{f}.json'
            if os.path.exists(p): r.update({norm(k):v[d][0] for k,v in json.load(open(p)).items() if json.loads(k).get('ridge',0)==0})
        R.append(r)
    return {k:np.array([r[k] for r in R]) for k in R[0] if all(k in r for r in R)}
c,g=column('core50'),column('gc6d'); best={}
for k in c:
    if k in g:
        d=json.loads(k); n=d['kind']+(' origin' if d.get('hull') is False else '')+(' extreme' if d['select']=='extreme' else '')
        best.setdefault(n,[]).append(((c[k].mean(0)+g[k].mean(0))/2,c[k],g[k],d))
print('method | mean AUROC, caught at 5 %, named | CORe50 | GC6D | AUROC per fold')
for n,v in sorted(best.items(),key=lambda x:-max(y[0][0] for y in x[1])):
    for m,a,b,d in sorted(v,key=lambda x:-x[0][0])[:2]:
        print(f'{n:13s}',m.round(2),a.mean(0).round(1),b.mean(0).round(1),a[:,0].round(1),b[:,0].round(1),{k:d[k] for k in d if k not in('kind','select','hull','centre')})
