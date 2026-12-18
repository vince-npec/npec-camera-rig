import sys
sys.path.insert(0,'/home/txoof/temp.nobackup/wt/npec-663-segmentation-plans/experiments/663-segmentation-plans/harness')
import steadiness as T, methods as M, run_baseline as R, geometry as G
names=list(M.METHODS)
pa=T.photos_a(); pc=T.photos_c()
print(len(pa),len(pc),len({p['id'] for p in pa+pc}))
ids=sorted({p['id'] for p in pa+pc})
data=T.collect(ids,names,'steady_13nov',workers=6)
out=G.BASELINE
allrows=[];sw=[]
for m in names:
    ch=T.pair_changes(pa,data,m)
    for r in T.summarise_changes(ch): r['method']=m; allrows.append(r)
    rms,n=T.pooled_rms(ch); print(m,'pairs-cells',len(ch),'pooled rms (>=1mm2)',rms,n)
    sw+=T.daily_swing(pc,data,m)
R.write_csv(out/'steady_a__bands.csv',allrows)
R.write_csv(out/'steady_c__swing.csv',sw)
for r in sw: print(r)
import sys as _s
if '--time' in _s.argv:
    sec=T.seconds_per_photo([p['id'] for p in pa],names)
    R.write_csv(out/'steady_seconds.csv',sec)
