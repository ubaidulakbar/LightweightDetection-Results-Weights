import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import csv, io, itertools, json, time
import numpy as np

from allocate_negatives import MODES
METRICS=('recall1','recall5','recall10','map','map_at_r')
DENS=('low','medium','high')
SHAPES=('circle','rectangle','triangle')
PHOTOS=('2','3-4','5-7','8-12')
PAIRS=list(itertools.combinations(range(len(MODES)),2))

def require(ok,msg):
    if not ok: raise ValueError(msg)

def rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))

def load(path,keys):
    with np.load(path,allow_pickle=False) as a:
        return {k:a[k] for k in keys.split()}

def col(r,k,dtype=str):
    return np.array([x[k] for x in r],dtype=dtype)

def seedpath(root):
    return next((root/k for k in ('seed_0','seed0') if (root/k).is_dir()),root)

def metadata(path,n):
    r=rows(path.read_bytes())
    ids=col(r,'identity_id')
    density=col(r,'density_group')
    require(len(set(ids))==len(r)==n and np.array_equal(col(r,'index',int),np.arange(n)),str(path))
    require(set(density)==set(DENS) and np.isfinite(col(r,'density',float)).all(),str(path)+' density')
    return r,ids,density

def ap_eer(p,n):
    s=np.r_[p,n]
    order=np.argsort(-s,kind='stable')
    end=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
    tp=np.r_[0,np.cumsum(order<len(p))[end]]
    cnt=np.r_[0,end+1]
    return (np.sum(np.diff(tp)*tp[1:]/cnt[1:])/len(p),
            np.interp(len(p),cnt,cnt-tp)/len(p))

def multiplicities(n,b,rng):
    ix=rng.integers(n,size=(b,n))+n*np.arange(b)[:,None]
    return np.bincount(ix.ravel(),minlength=b*n).reshape(b,n).astype(float)

def backend(device):
    if device!='cpu':
        try:
            import torch
            if torch.cuda.is_available():
                return torch
        except ImportError:
            pass
    require(device!='cuda','CUDA unavailable. Use --device auto or cpu.')
    return None

def resample(values,strata,rng,args,torch):


    gpu=torch is not None and len(values)>=256
    if gpu: matrix=torch.as_tensor(values,device='cuda',dtype=torch.float64)
    indices=[np.flatnonzero(strata==s) for s in np.unique(strata)]
    out=[]
    for k in range(0,args.draws,args.batch):
        b=min(args.batch,args.draws-k)
        if len(indices)==1:
            w=multiplicities(len(values),b,rng)
        else:
            w=np.zeros((b,len(values)))
            for ix in indices: w[:,ix]=multiplicities(len(ix),b,rng)
        if gpu: out.append((torch.as_tensor(w,device='cuda')@matrix).cpu().numpy())
        else: out.append(w@values)
    return np.vstack([values.sum(0),*out])

def summary(v):
    interval=np.percentile(v[1:]*100,[2.5,97.5]) if len(v)>1 else ('','')
    return dict(estimate=100*v[0],lower95=interval[0],upper95=interval[1])

class Study:
    def __init__(self,args,torch,ref):
        self.args,self.torch,self.ref=args,torch,ref
        self.rng=np.random.default_rng(args.seed)
        self.boot=[]; self.est=[]; self.diffs=[]; self.inter=[]; self.cover=[]; self.checks=[]
    def report(self,panel,axis,group,metric,weight,v,context):
        if len(v)>1: self.boot.append(v.copy())
        common=dict(panel=panel,axis=axis,group=group,metric=metric,weighting=weight,**context)
        for i,m in enumerate(MODES):
            self.est.append(dict(**common,mode=m,**summary(v[:,i])))
            if axis=='overall' and (not panel.startswith('fixed') or weight=='triplet'):
                name=panel if panel.startswith('fixed') else panel+'_'+weight
                key=(name,metric,m)
                err=abs(self.ref[key]-100*v[0,i])
                require(err<1e-5,'Bootstrap mismatch '+str(key)+' '+str(err))
                self.checks.append(err)
        for i,j in PAIRS:
            self.diffs.append(dict(**common,first=MODES[i],second=MODES[j],**summary(v[:,i]-v[:,j])))
    def panel(self,panel,y,m,axes,base=None,scores=None):
        fixed=base is not None
        require(m.shape==(len(y),len(MODES),1 if fixed else 5) and np.all((m>=0)&(m<=1)),panel)
        raw='triplet' if fixed else 'query'
        metric_names=('recall1',) if fixed else METRICS
        n=len(axes[0][1])
        require(y.min()>=0 and y.max()<n,panel+' label range')
        counts=np.bincount(y,minlength=n)
        sums=np.zeros((n,m.shape[1]*m.shape[2]))
        np.add.at(sums,y,m.reshape(len(y),-1))
        for axis,labels,groups in [('overall',np.repeat('all',n),('all',)),*axes]:
            gaps={}
            for group in groups:
                eligible=labels==group
                ids=np.flatnonzero(eligible & (counts>0))
                require(len(ids)>0,panel+' empty '+group)
                c=counts[ids]
                means=sums[ids]/c[:,None]
                values=np.column_stack([c,np.ones(len(c)),sums[ids],means])
                strata=np.zeros(len(c))
                if fixed:
                    keys,inv=np.unique(base[ids],return_inverse=True)
                    agg=np.zeros((len(keys),values.shape[1]))
                    np.add.at(agg,inv,values)
                    values=agg
                    strata=np.array([self.shapes[ids[inv==i][0]] for i in range(len(keys))])

                bootstrap=axis!='overall' and (not fixed or panel=='fixed_stamp_hard')
                if bootstrap:
                    r=resample(values,strata,self.rng,self.args,self.torch)
                else:
                    r=values.sum(0,keepdims=True)
                context=dict(observations=int(c.sum()),identities=len(ids),clusters=len(values) if bootstrap else '',
                             resampling=('base_within_shape' if fixed else 'identity') if bootstrap else 'descriptive')
                self.cover.append(dict(panel=panel,axis=axis,group=group,eligible_ids=int(eligible.sum()),
                                       min_per_id=int(c.min()),max_per_id=int(c.max()),**context))
                for b,w in enumerate((raw,'identity')):
                    data=r[:,2:].reshape(len(r),2,len(MODES),-1)[:,b]/r[:,b,None,None]
                    for j,k in enumerate(metric_names):
                        self.report(panel,axis,group,k,w,data[:,:,j],context)
                        if bootstrap and k in ('recall1','map'):
                            gaps[group,w,k]=data[:,4,j]-data[:,5,j]
                if fixed:
                    mask=eligible[y]
                    vals=np.array([ap_eer(p[mask],q[mask]) for p,q in scores])
                    for j,k in enumerate(('pooled_ap','eer')):
                        self.report(panel,axis,group,k,raw,vals[None,:,j],dict(context,clusters='',resampling='descriptive'))


            if gaps and not (fixed and axis=='density'):
                comparisons=list(itertools.combinations(groups,2)) if axis=='shape' else [(groups[0],groups[-1])]
                for lo,hi in comparisons:
                    for w,k in sorted({(a,b) for g,a,b in gaps if g==lo}):
                        self.inter.append(dict(panel=panel,axis=axis,group_a=hi,group_b=lo,weighting=w,metric=k,
                            contrast='(matched_partial-matched_concentrated) A minus B',**summary(gaps[hi,w,k]-gaps[lo,w,k])))
        print(panel,'verified',flush=True)

def run(args):
    start=time.perf_counter()
    root=seedpath(args.retrieval)
    fixed=seedpath(args.fixed)
    meta=args.fixed/'fixed'/'identities.csv'
    if not meta.exists(): meta=args.fixed.parent/'fixed'/'identities.csv'
    files=[fixed/m/'triplet_scores.npz' for m in MODES]
    if all((args.fixed/(m+'triplet_scores.npz')).exists() for m in MODES):
        files=[args.fixed/(m+'triplet_scores.npz') for m in MODES]
    needed=[meta,args.bootstrap/'estimates.csv',*files]
    if not args.fixed_only:
        needed+=[args.sensitivity/'metrics.csv']+[root/d/'identities.csv' for d in ('stamp','sop')]
        needed+=[root/d/m/'full.npz' for d in ('stamp','sop') for m in MODES]
    missing=[str(p) for p in needed if not p.is_file()]
    require(not missing,'Missing files:\n'+'\n'.join(missing))
    require(not args.out.exists(),'Choose a new folder with --out')
    require(args.draws>=100 and args.batch>0,'Invalid draw count or batch')
    torch=backend(args.device)
    device=torch.cuda.get_device_name() if torch is not None else 'CPU'
    print('Device:',device,flush=True)
    protocol=json.loads((args.bootstrap/'protocol.json').read_text())
    require(protocol['training_seed']==args.training_seed and protocol['complete'],'Bootstrap protocol')
    ref={(r['panel'],r['metric'],r['mode']):float(r['estimate']) for r in rows((args.bootstrap/'estimates.csv').read_bytes())}
    study=Study(args,torch,ref)
    r,ids,den=metadata(meta,627)
    shapes=col(r,'shape'); base=col(r,'base_id')
    shape_map=dict(zip(ids,shapes))
    require(set(shapes)==set(SHAPES) and len(set(base))==36 and
            all(len(set(shapes[base==b]))==1 for b in set(base)),'Stamp groups')
    study.shapes=shapes
    z=[load(f,'identity_ids base_ids identity_shapes triplet_id labels negative_labels hard reverse_id positive_score negative_score') for f in files]
    a=z[0]['labels']; b=z[0]['negative_labels']; t=np.arange(len(a))
    hard=base[a]==base[b]
    require(len(a)==13386 and hard.sum()==12132 and np.all(a!=b) and np.array_equal(a[t^1],b)
            and np.all(shapes[a]==shapes[b]) and len(set(zip(a,b)))==len(a),'Triplet manifest')
    for f in z:
        for k,v in [('labels',a),('negative_labels',b),('triplet_id',t),('reverse_id',t^1),('hard',hard),
                    ('identity_ids',ids),('identity_shapes',shapes),('base_ids',base)]:
            require(np.array_equal(f[k],v),'Fixed Stamp alignment '+k)
        require(np.isfinite(f['positive_score']+f['negative_score']).all(),'Invalid scores')
    for name,mask in [('hard',hard),('moderate',~hard),('combined',np.ones(len(a),bool))]:
        scores=[(f['positive_score'][mask],f['negative_score'][mask]) for f in z]
        m=np.stack([p>q for p,q in scores],1)[:,:,None].astype(float)
        study.panel('fixed_stamp_'+name,a[mask],m,[('density',den,DENS),('shape',shapes,SHAPES)],base,scores)
    if not args.fixed_only:
        for d,n in [('stamp',627),('sop',11316)]:
            r,keys,den=metadata(root/d/'identities.csv',n)
            fs=[load(root/d/m/'full.npz','labels query_index metrics metric_names') for m in MODES]
            y=fs[0]['labels']
            require(np.array_equal(np.bincount(y,minlength=n),col(r,'queries',int)),d+' query counts')
            for f in fs:
                require(np.array_equal(f['labels'],y) and np.array_equal(f['query_index'],np.arange(len(y)))
                        and tuple(f['metric_names'])==METRICS,d+' full alignment')
            m=np.stack([f['metrics'] for f in fs],1).astype(float)
            axes=[('density',den,DENS)]
            if d=='stamp':
                require(set(keys)==set(ids),'Stamp identities differ')
                axes.append(('shape',np.array([shape_map[k] for k in keys]),SHAPES))
            else:
                count=col(r,'images',int)
                require(np.array_equal(count,np.bincount(y)) and count.min()==2 and count.max()<=12,'SOP photo counts')
                axes.append(('photos',np.array(PHOTOS)[np.digitize(count,[3,5,8])],PHOTOS))
            study.panel(d+'_original',y,m,axes)
        pairs=[load(args.sensitivity/(mode+'_paired.npz'),'query_index labels original clean metric_names') for mode in MODES]
        idx=pairs[0]['query_index']
        require(len(idx)==58648 and np.all(np.diff(idx)>0) and idx[0]>=0 and idx[-1]<len(y),'SOP filtered indices')
        for i,f in enumerate(pairs):
            require(np.array_equal(f['query_index'],idx) and np.array_equal(f['labels'],y[idx]) and
                    tuple(f['metric_names'])==METRICS and np.array_equal(f['original'],m[idx,i]),'Sensitivity analysis alignment')
        for key,panel in [('original','matched_original_gallery'),('clean','clean_gallery')]:
            vals=np.stack([f[key] for f in pairs],1).astype(float)
            study.panel('sop_'+panel,y[idx],vals,axes)
    require(len(study.checks)==(9 if args.fixed_only else 49)*len(MODES),'Incomplete Bootstrap check')
    info=dict(scope='fixed Stamp only' if args.fixed_only else 'all',training_seed=args.training_seed,draws=args.draws,bootstrap_seed=args.seed,
              device=device,seconds=round(time.perf_counter()-start,3),bootstrap_checks=len(study.checks),max_error_pp=max(study.checks),
              groups='Evaluation density bins per panel. SOP original image counts 2, 3-4, 5-7, 8-12 held fixed across panels. Stamp shape by identity. Fixed density refers to anchor.',
              weighting='Equal queries/triplets or equal represented identities. AP and EER on fixed pairs use pooled scores. Lower EER is better.',
              units='Estimates in percent. Differences first minus second and interactions in percentage points.',
              inference='Exploratory paired 95% percentile intervals. Conditional on this seed and fixed galleries. No multiplicity correction. Blank intervals indicate descriptive results. See Bootstrap for overall intervals.',
              bootstrap='Within subgroup resample query identities for retrieval, base groups within shape for hard Stamp R1. Matched and clean intervals are separate. No interval for cross-base triplets, fixed AP/EER, or hard density interactions.',
              contrasts='Matched Partial minus Matched Concentrated gap in A minus gap in B. Shape pairs, high vs low density and 8-12 vs 2 photos. Interpret as exploratory.')
    args.out.mkdir(parents=True)
    np.save(args.out/'subgroup_draws.npy',np.stack(study.boot),allow_pickle=False)
    for name,table in [('estimates',study.est),('differences',study.diffs),('interactions',study.inter),('coverage',study.cover)]:
        path=args.out/(name+'.csv')
        with path.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader();w.writerows(table)
    (args.out/'protocol.json').write_text(json.dumps(info,indent=2),encoding='utf8')
