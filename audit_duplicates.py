import csv, hashlib, json
from collections import Counter, defaultdict
import numpy as np

from allocate_negatives import MODES
KEYS = ('recall1','recall5','recall10','map','map_at_r')

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(p,records):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def column(r,k):
    return np.array([int(x[k]) for x in r])

def manifest(d,name):
    r=rows(d/(name+'.csv'))
    h=[x['input_hash'] for x in r]
    check(len(r)>0 and all(h) and np.array_equal(column(r,'index'),np.arange(len(r))),str(d/name))
    a=json.loads((d/'audit.json').read_text())
    check(len(r)==a[name] and hashlib.sha256(np.array(h).tobytes()).hexdigest()==a[name+'_sha256'],
          'Manifest fingerprint mismatch '+str(d/name))
    return r,h,column(r,'label')

def stamp(d,g,q,gh,qh,out):
    cases=rows(d/'cases.csv')
    check(len(cases)==6066,'Expected all 6066 Stamp cases')
    check(len(set(gh))==len(gh) and len(set(qh))==len(qh) and not set(gh).intersection(qh),
          'Stamp gallery/query overlap or duplicate')
    labels=defaultdict(set)
    for c in cases:
        for role in ('anchor','positive','negative'):
            labels[c[role+'_hash']].add(c['negative_label' if role=='negative' else 'label'])
    gal={h:str(i) for i,h in enumerate(gh)}
    freq=Counter()
    reasons=Counter()
    for j,c in enumerate(cases):
        role=c['full_query']
        check(role in ('anchor','positive') and int(c['case_index'])==j,'Case order/role')
        h=c[role+'_hash']
        i=int(c['query_index'])
        why='gallery_copy' if h in gal else 'conflicting_labels' if len(labels[h])>1 else ''
        check(why==c['query_exclusion'] and (h not in gal or gal[h]==c['label']),f'Case {j} exclusion')
        reasons[why or 'included']+=1
        if why:
            check(i==-1,f'Excluded case {j} has query')
        else:
            check(0<=i<len(q) and qh[i]==h and q[i]['label']==c['label'] and
                  q[i]['identity']==g[int(c['label'])]['identity'],f'Bad mapping case {j}')
            freq[i]+=1
    check(len(freq)==len(q),'Unreferenced Stamp queries')
    counts=Counter(x['label'] for x in q)
    write(out/'stamp_coverage.csv',[dict(identity=x['identity'],queries=counts[x['label']]) for x in g])
    return dict(cases=len(cases),case_counts=dict(reasons),unique_queries=len(q),gallery=len(g),
                represented_ids=len(counts),missing_ids=len(g)-len(counts),repeated_uses=sum(freq.values())-len(q),
                exact_gallery_overlap=0,query_roles=dict(Counter(c['full_query'] for c in cases)))

def rerank(z,y,idx,block):

    g=np.ascontiguousarray(z[idx],dtype=np.float32)
    lab=y[idx]
    check(np.isfinite(g).all() and np.allclose(np.linalg.norm(g,axis=1),1,atol=1e-4),'Bad embeddings')
    m=np.empty((len(idx),5),float)
    for start in range(0,len(idx),block):
        ix=np.arange(start,min(start+block,len(idx)))
        s=g[ix]@g.T
        s[np.arange(len(ix)),ix]=-np.inf
        order=np.argsort(-s,axis=1,kind='stable')[:,:-1]
        hit=lab[order]==lab[ix,None]
        n=hit.sum(1)
        check(n.min()>0,'Missing positive')
        first=hit.argmax(1)+1
        r,k=np.nonzero(hit)
        prec=(np.arange(len(r))+1-(np.cumsum(n)-n)[r])/(k+1)
        m[ix]=np.column_stack([first<=1,first<=5,first<=10,np.bincount(r,prec)/n,
                              np.bincount(r,prec*(k<n[r]))/n])
    return m

def run(root,out,block,training_seed,device):
    if (root/'seed_0').is_dir():
        root=root/'seed_0'
    files=['status.json','metrics.csv','stamp/cases.csv']
    for ds in ('stamp','sop'):
        files += [ds+'/'+x for x in ('audit.json','gallery.csv','queries.csv')]
        files += [ds+'/'+m+'/full.npz' for m in MODES]
    files += ['sop/'+m+'/embeddings.npz' for m in MODES]
    missing=[str(root/x) for x in files if not (root/x).is_file()]
    check(not missing,'Missing original Evaluation files:\n'+'\n'.join(missing))
    status=json.loads((root/'status.json').read_text())
    check(status['complete'] and not status['preflight'],'Incomplete Evaluation')
    baseline=rows(root/'metrics.csv')
    check(not out.resolve().is_relative_to(root.resolve()),'Choose a separate output directory')
    out.mkdir(parents=True,exist_ok=False)
    info={'input':str(root),'seed':training_seed,'units':'fractions','duplicate_rule':'Exclude all instances of repeated RGB hashes, then remove identities with fewer than two remaining images.'}
    reports=[]
    def report(panel,mode,m,y):
        w=1/np.bincount(y)[y]
        reports.append(dict(dataset=ds,mode=mode,panel=panel,queries=len(y),identities=len(set(y)),
                            **dict(zip(KEYS,m.mean(0))),**{'identity_'+k:v for k,v in zip(KEYS,np.average(m,axis=0,weights=w))}))
    for ds in ('stamp','sop'):
        d=root/ds
        g,gh,gy=manifest(d,'gallery')
        q,qh,y=manifest(d,'queries')
        check(np.array_equal(np.unique(gy),np.arange(len(set(gy)))),ds+' labels')
        if ds=='stamp':
            check(len(g)==627 and np.array_equal(gy,np.arange(len(g))),'Stamp gallery')
            info[ds]=stamp(d,g,q,gh,qh,out)
        else:
            check(len(g)==60502 and len(set(y))==11316 and q==g,'SOP gallery/query mismatch')
            counts=Counter(gh)
            groups=defaultdict(set)
            for x in g:
                groups[x['input_hash']].add(x['identity'])
            unique=np.array([counts[h]==1 for h in gh])
            keep=unique & (np.bincount(y[unique],minlength=len(set(y)))[y]>=2)
            idx=np.flatnonzero(keep)
            check(len(idx)>0,'Empty clean gallery')
            write(out/'sop_filter.csv',[dict(index=i,identity=g[i]['identity'],input_hash=h,
                  copies=counts[h],identities=len(groups[h]),keep=int(keep[i])) for i,h in enumerate(gh)])
            info[ds]=dict(images=len(g),repeated_hash_groups=sum(n>1 for n in counts.values()),
                 cross_identity_groups=sum(len(v)>1 for v in groups.values()),removed_duplicate_rows=int((~unique).sum()),
                 removed_singletons=int((unique & ~keep).sum()),retained=len(idx),retained_ids=len(set(y[idx])))
        print(ds,info[ds],flush=True)
        for mode in MODES:
            folder=d/mode
            with np.load(folder/'full.npz',allow_pickle=False) as f:
                m=f['metrics'].astype(float)
                check(tuple(f['metric_names'])==KEYS and np.array_equal(f['labels'],y) and
                      np.array_equal(f['query_index'],np.arange(len(y))) and m.shape==(len(y),5)
                      and np.all((m>=0)&(m<=1)),str(folder)+' alignment')
                top=f['top_indices'][:,0]
                check(np.all((top>=0)&(top<len(g))) and (ds!='sop' or np.all(top!=np.arange(len(y))))
                      and np.array_equal(gy[top]==y,m[:,0]),str(folder)+' top-1 check')
            report('original',mode,m,y)
            ref,=[r for r in baseline if r['dataset']==ds and r['mode']==mode and r['protocol']=='full' and int(r['seed'])==training_seed]
            for k in (*KEYS,*('identity_'+k for k in KEYS)):
                check(abs(reports[-1][k]-float(ref[k]))<1e-7,str(folder)+' '+k)
            if ds=='sop':
                print('SOP',mode,flush=True)
                with np.load(folder/'embeddings.npz',allow_pickle=False) as f:
                    check(np.array_equal(f['gallery_labels'],y) and np.array_equal(f['query_labels'],y),'SOP labels')
                    z=f['gallery']
                    check(len(z)==len(y),'SOP embeddings')
                if len(idx)==len(y):
                    clean=m.copy()
                elif device=="cuda":
                    import torch, evaluate_retrieval as gallery
                    with torch.inference_mode():
                        gg=torch.as_tensor(z[idx],dtype=torch.float32,device=device)
                        check(torch.isfinite(gg).all().item() and (gg.norm(dim=1)-1).abs().max().item()<1e-4,'Invalid SOP embeddings')
                        clean=gallery.compute_ranks(gg,gg,y[idx],y[idx],None,True,block)['full']['metrics'].astype(float)
                        del gg
                else:
                    clean=rerank(z,y,idx,block)
                report('matched_original_gallery',mode,m[idx],y[idx])
                report('clean_gallery',mode,clean,y[idx])
                np.savez_compressed(out/(mode+'_paired.npz'),query_index=idx,labels=y[idx],
                                    metric_names=KEYS,original=m[idx],clean=clean)
    write(out/'metrics.csv',reports)
    lines=[json.dumps(info,indent=2),'\nDataset Mode Panel R1 R5 R10 mAP mAP@R (%)']
    for r in reports:
        lines.append(' '.join([r['dataset'],r['mode'],r['panel']]+[f'{100*r[k]:.4f}' for k in KEYS]))
    lines.append('SOP clean minus matched original (percentage points, same queries)')
    for mode in MODES:
        a,b=[r for r in reports if r['dataset']=='sop' and r['mode']==mode and r['panel']!='original']
        lines.append(mode+' '+' '.join(f'{100*(b[k]-a[k]):+.4f}' for k in KEYS))
    (out/'summary.txt').write_text('\n'.join(lines),encoding='utf8')
    (out/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf8')
