import json,sys
n,folds=sys.argv[1],sys.argv[2:]; out={}
for d in ('core50','gc6d'):
    r=[json.load(open(f'logs/novelty/{n}_{d}_{f}.json')) for f in folds]
    for k in r[0]:
        if all(k in x for x in r): out.setdefault(k,{})[d]=[x[k][d][0] for x in r]
json.dump({k:v for k,v in out.items() if len(v)==2},open(f'logs/novelty/{n}.json','w'))
