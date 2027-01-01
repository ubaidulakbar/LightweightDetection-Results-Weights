import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

import numpy as np

from allocate_negatives import audit, allocate, verify, quotas, MODES
from study_reference import REFERENCE, SPLITS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def assignment_checks():
    n = 128
    ids = np.arange(n)[:, None]
    neighbours = ((ids + np.arange(1, 33)) % n).astype(np.int32)
    mask = np.zeros((n, n), dtype=bool)
    mask[ids, neighbours] = True
    for mode in MODES:
        row = quotas(0, 'sop', mode)[0]
        counts = np.sort(row.reshape(-1))[:n//2]
        if mode == 'unrestricted':
            counts = np.arange(n//2) % 5
        counts = np.concatenate([counts,8-counts]).astype(np.int32)
        rng = np.random.default_rng(37)
        rng.shuffle(counts)
        for _ in range(20):
            assigned = allocate(neighbours, mask, counts, rng)
            if assigned is not None:
                verify(assigned, mask, counts)
                break
        else:
            raise ValueError(f'Assignment test failed for {mode}')
    print('All six policies passed the synthetic negative assignment checks.')


def split_checks():
    for dataset in ('stamp','sop'):
        home = SPLITS / dataset
        meta = json.loads((home/'summary.json').read_text(encoding='utf8'))
        ids = []
        for filename,part in [('identities','train'),('validation','validation')]:
            with (home/(filename+'.csv')).open(encoding='utf-8-sig',newline='') as f:
                rows = list(csv.DictReader(f))
            check(len(rows)==meta[part+'_identities'], 'Identity count changed')
            check(sum(int(r['image_count']) for r in rows)==meta[part+'_images'], 'Image count changed')
            check(all(int(r['identity_index'])==i for i,r in enumerate(rows)), 'Identity order changed')
            ids.extend(r['identity_id'] for r in rows)
        check(len(ids)==len(set(ids)) and hashlib.sha256(np.array(ids).tobytes()).hexdigest()==meta['identity_hash'],
              'Identity split changed')
    schedules = audit()
    expected = json.loads((SPLITS/'schedule_hashes.json').read_text(encoding='utf8'))
    check([r['schedule_sha256'] for r in schedules]==expected, 'Quota schedule mismatch')
    print('Both identity splits and all 36 schedules verified.')
    return schedules


def check_results(folder, schedules, tolerance):
    packed = folder.is_file()
    z = zipfile.ZipFile(folder) if packed else None
    try:
        def read(name):
            if packed:
                return z.read(name).decode('utf-8-sig')
            return (folder/name).read_text(encoding='utf-8-sig')

        def rows(name):
            return list(csv.DictReader(io.StringIO(read(name))))

        expected = {(r['dataset'],r['mode'],str(r['seed'])): r['schedule_sha256'] for r in schedules}
        def key(row):
            return row['dataset'],row['mode'],row['seed']
        actual = rows('schedule.csv')
        check(len(actual)==36 and {key(r):r['schedule_sha256'] for r in actual}==expected,'Schedule table mismatch')
        exposure=rows('exposure.csv')
        check(len(exposure)==36 and {key(r) for r in exposure}==set(expected),'Missing runs')
        for r in exposure:
            check(r['verified']=='1','Unverified exposure')
            if r['mode'].startswith('matched_') or r['mode']=='balanced':
                check(r['min_assigned']==r['max_assigned']=='320','Cumulative assignment mismatch')
        by_seed={}
        for i in range(3):
            for panel in ('gallery','fixed'):
                check(json.loads(read(f'{panel}/seed_{i}/status.json'))['complete'], 'Incomplete evaluation')
            for row in rows(f'bootstrap/seed_{i}/estimates.csv'):
                by_seed[i,row['panel'],row['mode'],row['metric']]=float(row['estimate'])
        check(len(by_seed)==1062,'Missing per-seed estimates')
        differences=[]
        for filename,fields,report in [('bootstrap_estimates',['panel','mode','metric'],'baseline'),
                                       ('retrieval',['dataset','mode','protocol','metric'],'retrieval')]:
            table=rows(f'combined/{filename}.csv')
            lookup={tuple(r[k] for k in fields):r for r in table}
            check(len(table)==len(lookup)==len(REFERENCE[report]),'Missing or duplicated metrics')
            for ref in REFERENCE[report]:
                index=tuple(ref[:-3])
                r=lookup[index]
                values=[float(r[f'seed_{i}']) for i in range(3)]
                if report=='baseline':
                    check(all(abs(v-by_seed[(i,*index)])<1e-7 for i,v in enumerate(values)),'Inconsistent seed estimates')
                check(abs(statistics.mean(values)-float(r['mean']))<1e-7 and
                      abs(statistics.stdev(values)-float(r['sample_sd']))<1e-7,'Inconsistent summary')
                differences.extend(abs(x-y) for x,y in zip(values,ref[-3:]))
        print(f'{len(differences)} reference values compared. Maximum difference {max(differences):.8f} percentage points.')
        check(max(differences)<=tolerance,'Metric drift exceeds the requested tolerance')
    finally:
        if z is not None:
            z.close()


def main():
    parser=argparse.ArgumentParser(description='Check the split, training schedules and optional six-policy results')
    parser.add_argument('--results',type=Path,help='Experiment directory or results_summary.zip')
    parser.add_argument('--tolerance',type=float,default=0.001,help='Allowed drift in percentage points')
    args=parser.parse_args()
    check(math.isfinite(args.tolerance) and args.tolerance>=0,'Use a nonnegative finite tolerance')
    schedules=split_checks()
    assignment_checks()
    if args.results:
        check_results(args.results,schedules,args.tolerance)


if __name__=='__main__':
    main()
