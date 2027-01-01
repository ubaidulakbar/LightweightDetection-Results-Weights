import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import csv, io, json, time
from itertools import combinations
import numpy as np

from allocate_negatives import MODES
KEYS=('recall1','recall5','recall10','map','map_at_r')
def check(condition,message):
    if not condition:
        raise ValueError(message)

def read(p):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def save(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def draws(n,b,rng):
    j=rng.integers(n,size=(b,n))+np.arange(b)[:,None]*n
    return np.bincount(j.ravel(),minlength=n*b).reshape(b,n).astype(float)

def retrieval(y,m,iterations,seed):

    _,i,n=np.unique(y,return_inverse=True,return_counts=True)
    totals=np.zeros((len(n),m.shape[1]*m.shape[2]))
    np.add.at(totals,i,m.reshape(len(y),-1))
    means=totals/n[:,None]
    rng=np.random.default_rng(seed)
    result=[]
    for start in range(0,iterations,64):
        w=draws(len(n),min(64,iterations-start),rng)
        if start==0:
            w=np.vstack([np.ones(len(n)),w])
        result.append(np.stack([(w@totals)/(w@n)[:,None],w@means/len(n)],1))
    return np.concatenate(result).reshape(iterations+1,2,*m.shape[1:])

def make_scorer(p,n,gpu):


    s=np.r_[p,n]
    order=np.argsort(-s,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
    pos=order<len(p)
    ix=order%len(p)
    win=(p>n).astype(float)
    if gpu:
        import torch
        cast=lambda x:torch.as_tensor(x,device='cuda')
        ix,ends,pos,win=map(cast,(ix,ends,pos,win))
    def score(w):
        if gpu:
            w=cast(w)
        total=w.sum(1)
        r1=(w*win).sum(1)/total
        v=w[:,ix]
        count=v.cumsum(1)[:,ends]
        tp=(v*pos).cumsum(1)[:,ends]
        if gpu:
            dt=torch.diff(tp,dim=1,prepend=torch.zeros_like(tp[:,:1]))
            ap=(dt*tp/count.clamp_min(1)).sum(1)/total
            j=(count<total[:,None]).sum(1)
            row=torch.arange(len(w),device='cuda')
            prev=(j-1).clamp_min(0)
        else:
            dt=np.diff(tp,axis=1,prepend=0)
            ap=(dt*tp/np.maximum(count,1)).sum(1)/total
            j=(count<total[:,None]).sum(1)
            row=np.arange(len(w))
            prev=np.maximum(j-1,0)

        x0=count[row,prev]*(j>0)
        y0=tp[row,prev]*(j>0)
        frac=(total-x0)/(count[row,j]-x0)
        eer=1-(y0+frac*(tp[row,j]-y0))/total
        if gpu:
            return torch.stack([r1,ap,eer],dim=1).cpu().numpy()
        return np.column_stack([r1,ap,eer])
    return score

def triplets(files,args,gpu):
    z=[read(p) for p in files]
    ref=z[0]
    a,b=ref['labels'],ref['negative_labels']
    ids=ref['identity_ids']
    base,g=np.unique(ref['base_ids'],return_inverse=True)
    shape=ref['identity_shapes']
    x,y=g[a],g[b]
    hard=x==y
    t=np.arange(len(a))
    check(len(ids)==len(set(ids))==627 and len(base)==36 and len(a)==13386 and hard.sum()==12132
          and np.all(a!=b) and len(set(zip(a,b)))==len(a) and np.all(shape[a]==shape[b]),'Fixed manifest')
    check(np.array_equal(ref['triplet_id'],t) and np.array_equal(ref['reverse_id'],t^1)
          and np.array_equal(a[t^1],b) and np.array_equal(ref['pair_id'],t//2)
          and np.array_equal(hard,ref['hard']),'Pair structure')
    for f in z:
        for k in ('triplet_id','pair_id','reverse_id','labels','negative_labels','identity_ids','base_ids','identity_shapes','hard'):
            check(np.array_equal(f[k],ref[k]),'Mismatch '+k)
        check(np.isfinite(f['positive_score']+f['negative_score']).all() and
              np.array_equal(f['negative_score'],f['negative_score'][t^1]),'Invalid scores')

    rng=np.random.default_rng(args.seed+2)
    weights=np.ones((args.draws+1,len(base)))
    for s in np.unique(shape):
        groups=np.unique(g[shape==s])
        check(len(groups)==12 and np.all(shape[np.isin(g,groups)]==s),'Base/shape mismatch')
        weights[1:,groups]=draws(len(groups),args.draws,rng)
    for panel,mask in [('hard',hard),('moderate',~hard),('combined',np.ones(len(a),bool))]:
        scorers=[make_scorer(f['positive_score'][mask],f['negative_score'][mask],gpu) for f in z]
        u,v=x[mask],y[mask]
        across=u!=v
        out=[]
        start_time=time.perf_counter()
        for start in range(0,len(weights),args.batch):
            w=weights[start:start+args.batch]


            mult=w[:,u].copy()
            mult[:,across]*=w[:,v[across]]
            check(np.all(mult.sum(1)>0),'Empty stratum')
            out.append(np.stack([fn(mult) for fn in scorers],1))
        print(panel,round(time.perf_counter()-start_time,2),'seconds',flush=True)
        yield panel,np.concatenate(out)

def run(args):
    start=time.perf_counter()
    gpu=False
    if args.device!='cpu':
        try:
            import torch
            gpu=torch.cuda.is_available()
        except ImportError:
            pass
    check(gpu or args.device!='cuda','CUDA unavailable. Use --device cpu or auto.')
    check(args.batch>0 and args.draws>=100 and args.seed>=0,'Invalid arguments')
    def folder(d):
        return next((d/s for s in ('seed_0','seed0') if (d/s).is_dir()),d)
    fixed=folder(args.fixed)
    root=folder(args.retrieval)
    files=[fixed/m/'triplet_scores.npz' for m in MODES]
    if not any(p.exists() for p in files) and all((fixed.parent/(m+'triplet_scores.npz')).exists() for m in MODES):
        files=[fixed.parent/(m+'triplet_scores.npz') for m in MODES]
    needed=files+[args.review/'metrics.csv']
    if not args.partial:
        needed += [root/d/m/'full.npz' for d in ('sop','stamp') for m in MODES]
    missing=[str(p) for p in needed if not p.is_file()]
    check(not missing,'Missing files:\n'+'\n'.join(missing))
    print('Fixed Stamp backend:', 'CUDA' if gpu else 'NumPy CPU',flush=True)
    points=[];differences=[];arrays={}
    def collect(panel,keys,data):
        check(np.isfinite(data).all() and data.shape==(args.draws+1,len(MODES),len(keys)),panel)
        arrays[panel]=data
        def stats(x):
            lo,hi=np.percentile(x[1:]*100,[2.5,97.5])
            return dict(estimate=x[0]*100,lower95=lo,upper95=hi)
        for j,k in enumerate(keys):
            for i,m in enumerate(MODES):
                points.append(dict(panel=panel,metric=k,mode=m,**stats(data[:,i,j])))
            for i,h in combinations(range(len(MODES)),2):
                differences.append(dict(panel=panel,metric=k,first=MODES[i],second=MODES[h],
                                       **stats(data[:,i,j]-data[:,h,j])))
    baseline=list(csv.DictReader(io.StringIO((args.review/'metrics.csv').read_text(encoding='utf-8-sig'))))
    paired=[read(args.review/(m+'_paired.npz')) for m in MODES]
    idx=paired[0]['query_index']
    lab=paired[0]['labels']
    check(len(idx)==58648 and len(np.unique(lab))==10978 and np.all(np.diff(idx)>0),'SOP filter')
    for f in paired:
        check(np.array_equal(idx,f['query_index']) and np.array_equal(lab,f['labels'])
              and tuple(f['metric_names'])==KEYS,'Unpaired filtered SOP')
    def compute(ds,panel,y,m,seed):
        check(m.shape==(len(y),len(MODES),5) and np.all((m>=0)&(m<=1)),panel)
        boot=retrieval(y,m,args.draws,seed)
        for i,mode in enumerate(MODES):
            r,=[r for r in baseline if (r['dataset'],r['mode'],r['panel'])==(ds,mode,panel)]
            for j,prefix in enumerate(('','identity_')):
                check(np.allclose(boot[0,j,i],[float(r[prefix+k]) for k in KEYS],rtol=0,atol=1e-7),
                      'Sensitivity analysis mismatch '+ds+panel+mode)
        for j,suffix in enumerate(('query','identity')):
            collect(ds+'_'+panel+'_'+suffix,KEYS,boot[:,j])
        print(ds,panel,'verified',flush=True)
        return boot
    if not args.partial:
        for ds in ('stamp','sop'):
            frames=[read(root/ds/m/'full.npz') for m in MODES]
            y=frames[0]['labels']
            for i,f in enumerate(frames):
                check(tuple(f['metric_names'])==KEYS and np.array_equal(f['query_index'],np.arange(len(y)))
                      and np.array_equal(y,f['labels']),ds+' unpaired')
                if ds=='sop':
                    check(np.array_equal(y[idx],lab) and np.array_equal(f['metrics'][idx],paired[i]['original']),
                          'SOP full/filtered mismatch')
            compute(ds,'original',y,np.stack([f['metrics'] for f in frames],1).astype(float),args.seed+(ds=='sop'))
    matched=compute('sop','matched_original_gallery',lab,np.stack([f['original'] for f in paired],1),args.seed+3)
    clean=compute('sop','clean_gallery',lab,np.stack([f['clean'] for f in paired],1),args.seed+3)
    for j,s in enumerate(('query','identity')):
        collect('sop_clean_minus_matched_'+s,KEYS,(clean-matched)[:,j])
    for panel,data in triplets(files,args,gpu):
        collect('fixed_stamp_'+panel,('recall1','pooled_ap','eer'),data)
    info=dict(complete=True,scope='filtered SOP and fixed Stamp only' if args.partial else 'all panels',
              training_seed=args.training_seed,bootstrap_seed=args.seed,draws=args.draws,modes=MODES,
              retrieval_metrics=KEYS,triplet_metrics=['recall1','pooled_ap','eer'],
              intervals='Paired percentile 95%, pointwise, no multiplicity adjustment. Conditional on this seed and fixed galleries.',
              sampling='Retrieval: query identities with replacement. Fixed Stamp: bases within shape, same-base weights once, cross-base weights multiplied. Moderate/combined are endpoint-weighted sensitivity analyses.',
              units='Estimates in percent, differences first minus second in pp. Clean minus matched in pp. Lower EER is better.',
              backend='CUDA' if gpu else 'CPU',seconds=round(time.perf_counter()-start,2),
              arrays='Fractions. Axis order: point then replicates, mode, metric.')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    save(out/'estimates.csv',points)
    save(out/'differences.csv',differences)
    (out/'protocol.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    np.savez_compressed(out/'draws.npz',**arrays)
