import csv, io, json, time, zipfile, hashlib
from itertools import combinations
import numpy as np

from allocate_negatives import MODES
METRICS = ('recall1','recall5','recall10','map','map_at_r')
PANELS = {'stamp':('stamp_original_query','fixed_stamp_hard','fixed_stamp_combined','fixed_stamp_moderate'),
          'sop':('sop_original_query','sop_matched_original_gallery_query','sop_clean_gallery_query')}
PHASES = ((1,10),(11,30),(31,60),(61,80),(71,80),(1,80))
TRACKS = ('loss','positive_cosine','negative_cosine','active','easy','semi_hard','hard',
          'near_active','other_active','near_hard','other_hard','near_loss','other_loss',
          'allocation_variance','similarity_mean','active_count_coverage','applied_active_coverage',
          'active_count_gini','applied_active_gini','train_seconds','epoch_seconds')

def check(ok,msg):
    if not ok: raise ValueError(msg)

class Source:
    def __init__(self,path,anchor):
        self.path=path
        self.z=None
        if path.is_file():
            self.z=zipfile.ZipFile(path)
            roots=[p[:-len(anchor)] for p in self.z.namelist() if p==anchor or p.endswith('/'+anchor)]
            check(len(roots)==1,f'Expected one {anchor} inside {path}')
            self.root=roots[0]
        else:
            self.root=path
            if (path/'seed_0'/anchor).is_file(): self.root=path/'seed_0'
            check((self.root/anchor).is_file(),f'Missing {anchor} in {path}')
        self.hashes={}
    def read(self,name):
        data=self.z.read(self.root+name) if self.z else (self.root/name).read_bytes()
        self.hashes[name]=hashlib.sha256(data).hexdigest()
        return data
    def table(self,name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig'))))
    def obj(self,name):
        return json.loads(self.read(name))

def ranks(x):
    x=np.asarray(x)
    return np.array([1+sum(x<a)+(sum(x==a)-1)/2 for a in x],float)

def main(args):
    t=time.perf_counter()
    check(not args.out.exists(),'Output exists. Select a new directory with --out.')
    a=Source(args.models,'stamp/settings.json')
    b=Source(args.bootstrap,'estimates.csv')
    protocol=b.obj('protocol.json')
    check(protocol['complete'] and protocol['scope']=='all panels' and protocol['training_seed']==args.training_seed,'Need the matching Bootstrap.')
    tests={}
    for r in b.table('estimates.csv'):
        key=r['panel'],r['mode'],r['metric']
        check(key not in tests,'Duplicate Bootstrap estimate')
        tests[key]=tuple(float(r[k]) for k in ('estimate','lower95','upper95'))
        v,lo,hi=tests[key]
        check(np.isfinite(tests[key]).all() and lo<=hi,'Bad Bootstrap estimate')
    curves=[]; phases=[]; runs=[]; links=[]; gaps=[]; associations=[]
    for ds,panels in PANELS.items():
        cfg=a.obj(ds+'/settings.json')
        check(cfg['epochs']==80 and cfg['selection']=='fixed_final_epoch' and cfg['dataset']==ds,'Training configuration')
        base=None
        for mode in MODES:
            folder=f'{ds}/{mode}/'
            h=a.table(folder+'history.csv')
            s=a.obj(folder+'summary.json')
            check((s['dataset'],s['mode'],s['seed'],s['epoch'])==(ds,mode,args.training_seed,80),folder+' metadata')
            check([int(r['epoch']) for r in h]==list(range(1,81)),folder+' epoch order')
            check(len(set(r['negative_hash'] for r in h))==80,folder+' repeated assignment')
            with np.load(io.BytesIO(a.read(folder+'validation.npz')),allow_pickle=False) as z:
                labels=z['labels']; m=z['metrics'].astype(float)
                check(tuple(z['metric_names'])==METRICS and m.shape==(len(labels),5) and
                      np.all((m>=0)&(m<=1)) and np.all(np.diff(m[:,:3],axis=1)>=0),folder+' validation data')
            match=(s['initial_hash'],[(r['pair_hash'],r['inventory_hash'],float(r['lr'])) for r in h],labels.tolist())
            if base is None: base=match
            check(match==base,folder+' initialization, training inputs, LR or validation order differ')
            for k,val in zip(METRICS,m.mean(0)):
                check(max(abs(val-float(s[k])),abs(val-float(h[-1][k])))<1e-6,folder+' validation '+k)
            valrows=[]
            for r in h:
                e=int(r['epoch'])
                check(int(r['triplets'])==8*cfg['train_identities'] and float(r['similar_share'])==0.5 and
                      int(r['exposure_min'])==int(r['exposure_max'])==8 and int(r['repeated_pairs'])==0,folder+' exposure')
                for prefix in ('','near_','other_'):
                    active,easy,semi,hard=[float(r[prefix+k]) for k in ('active','easy','semi_hard','hard')]
                    check(min(active,easy,semi,hard)>=0 and abs(easy+active-1)<1e-7 and abs(semi+hard-active)<1e-7,folder+' difficulty')
                check(abs(float(r['active'])-(float(r['near_active'])+float(r['other_active']))/2)<1e-7,folder+' active strata')
                vals={k:float(r[k]) for k in TRACKS}
                check(np.isfinite(list(vals.values())).all() and vals['epoch_seconds']>=vals['train_seconds']>0,folder+' times')
                valid=e==1 or e%5==0
                check(all(bool(r[k])==valid for k in METRICS),folder+' validation schedule')
                if valid:
                    check(all(0<=float(r[k])<=1 for k in METRICS),folder+' validation range')
                    valrows.append(r)
                curves.append(dict(dataset=ds,mode=mode,epoch=e,lr=r['lr'],**vals,skipped_updates=r['skipped_updates'],
                              skipped_triplets=r['skipped_triplets'],**{'val_'+k+'_pct':100*float(r[k]) if valid else '' for k in METRICS}))
            for start,end in PHASES:
                rows=h[start-1:end]
                phases.append(dict(dataset=ds,mode=mode,start=start,end=end,
                              **{k:np.mean([float(r[k]) for r in rows]) for k in TRACKS}))
            def total(key): return sum(float(r[key]) for r in h)
            def avg(key,start=1,end=80): return np.mean([float(r[key]) for r in h[start-1:end]])
            check(abs(total('epoch_seconds')-s['seconds'])<.01 and total('skipped_updates')==s['skipped_updates'],folder+' totals')
            peak=max(valrows,key=lambda r:float(r['recall1']))
            final=float(s['recall1'])
            late=[float(r['recall1']) for r in valrows if int(r['epoch'])>=60]
            row=dict(dataset=ds,mode=mode,epochs=80,triplets=int(total('triplets')),
                     skipped_updates=int(total('skipped_updates')),skipped_triplets=int(total('skipped_triplets')),
                     skipped_triplets_pct=100*total('skipped_triplets')/total('triplets'),
                     train_s=total('train_seconds'),epoch_total_s=total('epoch_seconds'),
                     outside_training_s=total('epoch_seconds')-total('train_seconds'),
                     median_train_s=np.median([float(r['train_seconds']) for r in h]),
                     early_loss=avg('loss',1,10),late_loss=avg('loss',71),
                     early_active_pct=100*avg('active',1,10),late_active_pct=100*avg('active',71),
                     late_hard_pct=100*avg('hard',71),late_semi_hard_pct=100*avg('semi_hard',71),
                     late_near_active_pct=100*avg('near_active',71),late_other_active_pct=100*avg('other_active',71),
                     late_active_coverage_pct=100*avg('active_count_coverage',71),
                     late_applied_coverage_pct=100*avg('applied_active_coverage',71),
                     cumulative_active_gini=s['cumulative_active_gini'],allocation_variance=avg('allocation_variance'),
                     peak_val_r1_epoch=int(peak['epoch']),peak_val_r1_pct=100*float(peak['recall1']),
                     first_recorded_95pct_of_peak_epoch=next(int(r['epoch']) for r in valrows if float(r['recall1'])>=.95*float(peak['recall1'])),
                     val_r1_change_60_80_pp=100*(final-late[0]),val_r1_range_60_80_pp=100*(max(late)-min(late)),
                     final_val_r1_pct=100*final,final_val_map_pct=100*float(s['map']))
            if mode=='balanced': ref=row.copy()
            for k in ('train_s','epoch_total_s'):
                row[k+'_vs_balanced_pct']=100*(row[k]/ref[k]-1)
            runs.append(row)
            for panel in panels:
                metric='pooled_ap' if panel.startswith('fixed') else 'map'
                r1,lo,hi=tests[panel,mode,'recall1']
                links.append(dict(panel=panel,**row,test_r1_pct=r1,test_r1_lower95=lo,test_r1_upper95=hi,
                                  precision_metric=metric,test_precision_pct=tests[panel,mode,metric][0],
                                  test_eer_pct=tests[panel,mode,'eer'][0] if metric=='pooled_ap' else ''))
        for panel in panels:
            panel_rows=[r for r in links if r['panel']==panel]
            for u,v in combinations(panel_rows,2):
                gaps.append(dict(panel=panel,first=u['mode'],second=v['mode'],
                    loss_delta=u['late_loss']-v['late_loss'],active_delta_pp=u['late_active_pct']-v['late_active_pct'],
                    hard_delta_pp=u['late_hard_pct']-v['late_hard_pct'],train_time_delta_s=u['train_s']-v['train_s'],
                    validation_r1_delta_pp=u['final_val_r1_pct']-v['final_val_r1_pct'],
                    test_r1_delta_pp=u['test_r1_pct']-v['test_r1_pct'],
                    precision_metric=u['precision_metric'],test_precision_delta_pp=u['test_precision_pct']-v['test_precision_pct']))
            for key in ('late_loss','late_active_pct','late_hard_pct','late_applied_coverage_pct','cumulative_active_gini',
                        'final_val_r1_pct','final_val_map_pct'):
                x=ranks([r[key] for r in panel_rows])
                for outcome in ('test_r1_pct','test_precision_pct'):
                    y=ranks([r[outcome] for r in panel_rows])
                    rho=float(np.corrcoef(x,y)[0,1]) if np.ptp(x) and np.ptp(y) else ''
                    associations.append(dict(panel=panel,training_measure=key,outcome=outcome,precision_metric=panel_rows[0]['precision_metric'],
                                             modes=len(MODES),spearman_descriptive=rho))
    info=dict(seed=args.training_seed,epoch=80,runs=len(runs),epochs_checked=len(curves),validation_metrics_checked=5*len(runs),
              elapsed_s=round(time.perf_counter()-t,5),numpy=np.__version__,
              scope='Exploratory, single training seed. Fixed epoch 80 only. No checkpoint selection or per-epoch test evaluation.',
              units='Columns ending pct are percentages, pp are percentage points, s are seconds. Activity, coverage and difficulty in curves and phases are fractions. Phases overlap for summary windows.',
              difficulty='Hard: negative cosine >= positive cosine. Active: positive hinge loss. Semi-hard: active and not hard. Logged forward passes include skipped updates.',
              validation='Stamp validation uses five synthetic views per reference. Original gallery and fixed triplet tests differ in protocol. Peaks describe recorded checkpoints only.',
              timing='Training is timed separately. Outside training includes assignment, logging, validation and other work inside epoch timers. No isolated sampler timing. Timings have no replication.',
              inference='Six modes per panel. Rank correlations are descriptive; blank if constant. Repeated panels are dependent. Test R1 intervals copied from Bootstrap. No test-based tuning.',
              models_files=a.hashes,bootstrap_files=b.hashes)
    args.out.mkdir(parents=True)
    for name,rows in [('runs',runs),('curves',curves),('phases',phases),('training_vs_test',links),('paired_differences',gaps),('rank_associations',associations)]:
        with (args.out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (args.out/'protocol.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
