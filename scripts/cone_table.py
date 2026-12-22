import json,sys,numpy as np
r=json.load(open(f'logs/novelty/{sys.argv[1]}.json')); n=int(sys.argv[2]) if len(sys.argv)>2 else 3; best={}
for k,v in r.items():
    d=json.loads(k); per={a:np.mean(b,0) for a,b in v.items()}; m=np.mean(list(per.values()),0)
    best.setdefault((d.pop('kind'),d.pop('select')),[]).append((m,per,d))
print('AUROC / new caught at 5 % false alarms / known named right (nearest region)')
for k,v in best.items():
    print(*k)
    for m,per,d in sorted(v,key=lambda x:-x[0][0])[:n]: print('  ',*m.round(1),'|',*(f"{a} {b.round(1).tolist()}" for a,b in per.items()) if len(per)>1 else '',d)
