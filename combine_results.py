import zipfile
from itertools import combinations
from pathlib import Path
import numpy as np
from analyse_supervision import rows, write, check, MODES, METRICS

SEEDS=range(3)
def stats(x,v=None):
    a=np.asarray(x,dtype=float)
    check(a.shape==(3,) and np.isfinite(a).all(),"Missing or nonfinite seed estimate")
    result={f'seed_{i}':a[i] for i in SEEDS}
    result.update(mean=a.mean(),sample_sd=a.std(ddof=1),lower95='',upper95='')
    if v is not None:
        check(abs(v[0]-a.mean())<1e-6 and np.isfinite(v).all(),'Bootstrap point estimate mismatch')
        result['lower95'],result['upper95']=np.percentile(v[1:],[2.5,97.5])
    return result

def aligned(files,keys):
    data=[rows(p) for p in files]
    check(len(set(map(len,data)))==1 and data[0],str(files[0])+' size mismatch')
    for group in zip(*data):
        meta={k:group[0][k] for k in keys}
        check(all(all(r[k]==val for k,val in meta.items()) for r in group),'Mismatched panel or observation counts '+str(meta))
        yield meta,group

def avgdata(sources):

    return sum(sources)/3

def combine_b(paths,dest):
    estimates=[]; differences=[]
    files=[np.load(d/'draws.npz',allow_pickle=False) for d in paths]
    try:
        for name in files[0].files:
            x=np.stack([f[name] for f in files])*100
            check(len(x)==3 and x.shape[2]==len(MODES),'Invalid bootstrap dimensions')
            keys=('recall1','pooled_ap','eer') if name.startswith('fixed_stamp') else METRICS
            for j,k in enumerate(keys):
                v=x[:,:,:,j]
                for i,mode in enumerate(MODES):
                    estimates.append(dict(panel=name,metric=k,mode=mode,**stats(v[:,0,i],v[:,:,i].mean(0))))
                for i,h in combinations(range(len(MODES)),2):
                    diff=v[:,:,i]-v[:,:,h]
                    differences.append(dict(panel=name,metric=k,first=MODES[i],second=MODES[h],
                        positive_seeds=int((diff[:,0]>0).sum()),**stats(diff[:,0],diff.mean(0))))
    finally:
        for f in files:f.close()
    for kind,table in [('estimates',estimates),('differences',differences)]:
        raw=[rows(d/(kind+'.csv')) for d in paths]
        for i,vals in enumerate(raw):
            check(len(vals)==len(table) and all(abs(float(r['estimate'])-s[f'seed_{i}'])<1e-7 for r,s in zip(vals,table)),'bootstrap consistency')
        write(dest/('bootstrap_'+kind+'.csv'),table)

def combine_c(paths,dest):
    arrays=[np.load(d/'subgroup_draws.npy',mmap_mode='r',allow_pickle=False) for d in paths]
    estimates=[];differences=[];interactions=[];gaps={}
    n=0
    fields='panel axis group metric weighting observations identities clusters resampling'.split()
    groups=list(aligned([p/'estimates.csv' for p in paths],fields+['mode']))
    for start in range(0,len(groups),len(MODES)):
        chunk=groups[start:start+len(MODES)]
        meta={k:chunk[0][0][k] for k in fields}
        check(tuple(r[0]['mode'] for r in chunk)==MODES,'Mode order')
        a=np.array([[float(t['estimate']) for t in r] for _,r in chunk])
        v=None
        if meta['resampling']!='descriptive':
            v=avgdata([t[n] for t in arrays])*100
            n+=1
            gaps[tuple(meta[k] for k in fields[:5])]=v[:,4]-v[:,5]
        for i,m in enumerate(MODES):
            estimates.append(dict(**meta,mode=m,**stats(a[i],None if v is None else v[:,i])))
        for i,j in combinations(range(len(MODES)),2):
            differences.append(dict(**meta,first=MODES[i],second=MODES[j],
                **stats(a[i]-a[j],None if v is None else v[:,i]-v[:,j])))
    check(all(len(t)==n for t in arrays),'Subgroup draws incomplete')
    for meta,r in aligned([p/'interactions.csv' for p in paths],'panel axis group_a group_b weighting metric contrast'.split()):
        def gap(g):
            return gaps[meta['panel'],meta['axis'],meta[g],meta['metric'],meta['weighting']]
        interactions.append(dict(**meta,**stats([t['estimate'] for t in r],gap('group_a')-gap('group_b'))))
    for name,tab in [('estimates',estimates),('differences',differences),('interactions',interactions)]:
        write(dest/('subgroups_'+name+'.csv'),tab)

def combine(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    def paths(name):return [root/name/f'seed_{s}' for s in SEEDS]
    combine_b(paths('bootstrap'),dest)
    combine_c(paths('subgroups'),dest)
    for stage,filename,keys,metrics,out in [
        ('gallery','metrics.csv','dataset mode protocol queries identities','recall1 recall5 recall10 map map_at_r identity_recall1 pooled_ap eer','retrieval'),
        ('fixed','metrics.csv','mode stratum shape triplets identities','recall1 identity_recall1 pooled_ap eer','triplet_accuracy'),
        ('sensitivity','metrics.csv','dataset mode panel queries identities','recall1 recall5 recall10 map map_at_r identity_recall1 identity_map','duplicate_sensitivity'),
        ('dynamics','runs.csv','dataset mode','late_loss early_loss early_active_pct late_active_pct late_hard_pct late_semi_hard_pct late_applied_coverage_pct cumulative_active_gini train_s epoch_total_s train_s_vs_balanced_pct skipped_triplets_pct peak_val_r1_epoch final_val_r1_pct final_val_map_pct','dynamics_training'),
        ('dynamics','paired_differences.csv','panel first second precision_metric','loss_delta active_delta_pp hard_delta_pp train_time_delta_s validation_r1_delta_pp test_r1_delta_pp test_precision_delta_pp','dynamics_contrasts')]:
        table=[]
        for meta,r in aligned([p/filename for p in paths(stage)],keys.split()):
            for k in metrics.split():
                if not r[0].get(k):continue
                factor=1 if stage=='dynamics' else 100
                table.append(dict(**meta,metric=k,**stats([factor*float(t[k]) for t in r])))
        write(dest/(out+'.csv'),table)
    lines=['Three training seeds | epoch 80 | held-out results','Recall@1 percent, sample SD. CI resamples test clusters conditional on the three seeds.','Panel  Mode  Seed0  Seed1  Seed2  Mean  SD  Lower95  Upper95']
    for r in rows(dest/'bootstrap_estimates.csv'):
        if r['metric']=='recall1' and (r['panel'].endswith('_query') or r['panel'].startswith('fixed_stamp_')) and 'minus' not in r['panel']:
            lines.append(r['panel']+'  '+r['mode']+'  '+'  '.join(f'{float(r[k]):.3f}' for k in ['seed_0','seed_1','seed_2','mean','sample_sd','lower95','upper95']))
    (dest/'read_first.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')

def package(root,validation_only):
    dest=root/('validation_only.zip' if validation_only else 'results_summary.zip')
    tmp=dest.with_suffix('.tmp')
    files=[root/'run.json',root/'schedule.csv',root/'exposure.csv',root/'comparisons.csv',root/'reproduction.json']+list((root/'supervision').glob('*.csv'))+[root/'supervision'/'summary.txt']
    if not validation_only:
        files+=list((root/'combined').glob('*.csv'))+[root/'combined'/'read_first.txt']
        names={'gallery':['metrics.csv','protocol.json','status.json','stamp/audit.json','stamp/duplicate_audit.json','sop/audit.json'],
               'fixed':['metrics.csv','protocol.json','status.json','paired_differences.csv'],
               'sensitivity':['audit.json','metrics.csv','stamp_coverage.csv'],
               'bootstrap':['protocol.json','estimates.csv','differences.csv'],
               'subgroups':['protocol.json','coverage.csv','interactions.csv','estimates.csv','differences.csv'],
               'dynamics':['protocol.json','runs.csv','curves.csv','phases.csv','training_vs_test.csv','paired_differences.csv','rank_associations.csv']}
        for stage,allowed in names.items():
            for seed in SEEDS:
                files.extend(root/stage/f'seed_{seed}'/n for n in allowed)
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:
            check(f.suffix in ('.txt','.csv','.json') and f.is_file() and f.resolve().is_relative_to(root.resolve()),'Unexpected review file '+str(f))
            z.write(f,f.relative_to(root).as_posix())
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and len(set(z.namelist()))==len(files) and all(Path(p).suffix in ('.csv','.json','.txt') for p in z.namelist()),'Archive verification failed')
    tmp.replace(dest)
    print('Verified review ZIP:',dest.resolve(),f'({dest.stat().st_size/1024:.0f} KiB)',flush=True)
