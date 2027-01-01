import numpy as np
from allocate_negatives import MODES, MATCHED_POLICIES, SIZES, quotas
from analyse_supervision import check, rows, write
from study_reference import REFERENCE
from combine_results import stats

def exposure(root):
    records=[]
    for i in range(3):
        for ds,n in SIZES.items():
            for mode in MODES:
                folder=root/'models'/f'seed_{i}'/ds/mode
                file=folder/'identity_epochs.npz'
                q=quotas(i,ds,mode)
                check(file.is_file(), f'Missing stored quota records: {file}')
                with np.load(file,allow_pickle=False) as z:
                    check(np.array_equal(q,z['near_count']),'Scheduled versus assigned quota mismatch')
                    used=z['near_seen'].astype(int)
                    seen=z['seen'].astype(int)
                    check(np.all((0<=used)&(used<=q)&(used<=seen)&(seen<=8)),'Invalid used counts')
                    applied=used.sum(0)
                    scheduled=q.sum(0)
                    row=dict(seed=i,dataset=ds,mode=mode,verified=1,
                        min_assigned=int(scheduled.min()),max_assigned=int(scheduled.max()),
                        assigned_sd=float(scheduled.std()),total_assigned_similar=int(scheduled.sum()),
                        count_at_320=int((scheduled==320).sum()),total_identities=n,
                        applied_min=int(applied.min()),applied_max=int(applied.max()),applied_mean=float(applied.mean()),
                        applied_sd=float(applied.std()),missed_similar_due_to_skips=int((scheduled-applied).sum()),
                        skipped_examples=int((8-seen).sum()),applied_at_320=int((applied==320).sum()))
                    if mode in MATCHED_POLICIES or mode=='balanced':
                        check(row['count_at_320']==n,'Unmatched cumulative exposure')
                    records.append(row)
    write(root/'exposure.csv',records)

def contrast(root):
    dest=root/'combined'
    tables=[]
    for src,keys in [('bootstrap_estimates','panel metric'),('retrieval','dataset protocol metric'),('dynamics_training','dataset metric')]:
        by={}
        for r in rows(dest/(src+'.csv')):
            k=tuple(r[j] for j in keys.split())
            by.setdefault(k,{})[r['mode']]=np.array([float(r[f'seed_{i}']) for i in range(3)])
        tables.append((src,by))
    val={}
    for r in rows(root/'supervision'/'summary.csv'):
        k=(r['dataset'],r['metric'])
        val.setdefault(k,{})[r['mode']]=np.array([float(r[f'seed_{i}']) for i in range(3)])
    tables.append(('validation',val))
    results=[]
    for src,by in tables:
        for k,group in by.items():
            check(set(group)==set(MODES),str(k))
            p=group['partial'];c=group['concentrated'];b=group['balanced']
            mp=group['matched_partial'];mc=group['matched_concentrated']
            for name,v in [('matched_partial - balanced',mp-b),('matched_concentrated - balanced',mc-b),
                    ('matched_partial - matched_concentrated',mp-mc),('matched_partial - partial',mp-p),
                    ('matched_concentrated - concentrated',mc-c),('partial - concentrated',p-c),
                    ('change in partial minus concentrated gap',(mp-mc)-(p-c))]:
                results.append(dict(source=src,panel='/'.join(k[:-1]),metric=k[-1],contrast=name,
                    positive_seeds=int((v>0).sum()),negative_seeds=int((v<0).sum()),**stats(v)))
    write(root/'comparisons.csv',results)
    orig={tuple(r[k] for k in ['panel','mode','metric']):r for r in rows(dest/'bootstrap_estimates.csv')}
    full={tuple(r[k] for k in ['dataset','mode','protocol','metric']):r for r in rows(dest/'retrieval.csv')}
    diffs=[]
    for table,name in [(orig,'baseline'),(full,'retrieval')]:
        for record in REFERENCE[name]:
            r=table[tuple(record[:-3])]
            for i,x in enumerate(record[-3:]):
                diffs.append(abs(x-float(r[f'seed_{i}'])))
    status=dict(comparisons=len(diffs),max_abs_difference_pp=max(diffs),count_above_0_001_pp=sum(x>.001 for x in diffs),
        interpretation='Comparison with the archived six-policy study. Inspect nontrivial drift before interpreting policy differences.')
    (root/'reproduction.json').write_text(__import__('json').dumps(status,indent=2),encoding='utf8')
    if max(diffs)>.001:print('WARNING: metric drift from archived study. See reproduction.json before interpreting results.')
