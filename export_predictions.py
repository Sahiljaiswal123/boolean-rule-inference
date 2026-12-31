"""Write predicted and published rules for every gene with 6+ regulators to a CSV.

    python3 export_predictions.py [output.csv]     several minutes; Linux or macOS

Default output: predicted_rules_6plus.csv beside this script (overwritten).
States are simulated from the published rules: 64 per gene, 5% noise.
"""
import csv,random,sys
import infer_rules as R
from multiprocessing import get_context
M=64
OUT=sys.argv[1] if len(sys.argv)>1 else R.os.path.join(R.os.path.dirname(R.os.path.abspath(__file__)),'predicted_rules_6plus.csv')
rules=R.load(R.MODELS); info=[]
for p in sorted(R.glob.glob(R.MODELS+'/*.pickle')):   # same order and filters as load()
    with open(p,'rb') as fh: tabs,inp,names=map(R._list,R._Unpickler(fh).load())
    for g,(t,r) in enumerate(zip(tabs,inp)):
        t,r=R._list(t),R._list(r);k=len(r)
        if k<2 or len(t)!=1<<k: continue
        ok=True
        for b in range(k):
            d={int(t[x|1<<b])-int(t[x]) for x in range(1<<k) if not x>>b&1}-{0}
            ok&=len(d)==1
        if ok: info.append((R.os.path.basename(p)[:-7],str(names[g]),[str(names[j]) for j in reversed(r)]))
assert len(info)==len(rules) and all(len(i[2])==len(r['signs']) for i,r in zip(info,rules))
idx=[i for i,r in enumerate(rules) if len(r['signs'])>=6]
PR={p:R.fit([r for r in rules if r['pub']!=p]) for p in {rules[i]['pub'] for i in idx}}
def dnf(r,n):
    k=len(r['signs']);f=r['table'];ab=0
    for b in range(k): ab|=(f&R.low(k,b))<<(1<<b)
    m=f&~ab;o=[]
    while m:
        x=m&-m;m^=x;x=x.bit_length()-1
        o.append('('+' AND '.join(('' if r['signs'][b]>0 else 'NOT ')+n[b] for b in range(k) if x>>b&1)+')')
    return ' OR '.join(o)
def one(i):
    r=rules[i];sg,k=r['signs'],len(r['signs']);rng=random.Random(i*1000+M)
    rows=[rng.randrange(1<<k) for _ in range(M)]
    cols=[sum((x>>b&1)<<j for j,x in enumerate(rows)) for b in range(k)]
    y=sum(((r['table']>>x&1)^(rng.random()<.05))<<j for j,x in enumerate(rows))
    seen=R.search(sg,cols,y,PR[r['pub']],seed=i);best=max(seen.values())
    g=rng.choice([t for t,s in seen.items() if s>best-1e-9]);tb=R.table(g,k);mo,ge,n=info[i]
    return [mo,ge,k,'yes' if tb==r['table'] else 'no',round(100*(1-(tb^r['table']).bit_count()/(1<<k)),1),
      R.text(g,n,sg), R.text(r['tree'],n,sg) if r['tree'] is not None else dnf(r,n)]
with get_context('fork').Pool(3) as p: out=p.map(one,idx,chunksize=4)
with open(OUT,'w',newline='') as fh:
    w=csv.writer(fh);w.writerow(['model','gene','regulators','exact_match','truth_table_match_%','predicted_rule','published_rule']);w.writerows(out)
print(len(out),'exact',sum(o[3]=='yes' for o in out),'mean table',sum(o[4] for o in out)/len(out))
