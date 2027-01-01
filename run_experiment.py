import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, gc, hashlib, json, time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import analyse_supervision as supervision
import combine_results as aggregate
from analyse_supervision import check, read, rows, MODES, write
from allocate_negatives import SIZES, audit
from study_reference import REFERENCE
import compare_policies as policies

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()

def write_json(p,data):
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf8')
    tmp.replace(p)


def code_signature():
    home=Path(__file__).resolve().parent
    h=hashlib.sha256()
    for p in sorted([*home.glob("*.py"),*(home/"splits").rglob("*")]):
        if p.is_file():
            h.update(p.relative_to(home).as_posix().encode())
            h.update(sha(p).encode())
    return h.hexdigest()

def input_signature(root):
    names=['train_stamp' if (root/'train_stamp').is_dir() else 'Training','train_SOP',
           'test_stamp/gallery','test_stamp/triplets','test_SOP']
    h=hashlib.sha256()
    for name in names:
        path=root/name
        check(path.is_dir(),f"Missing input folder {path}")
        for f in sorted(path.rglob('*')):
            if f.is_file() and not f.name.startswith('.'):
                st=f.stat()
                h.update(str((f.relative_to(root).as_posix(),st.st_size,st.st_mtime_ns)).encode())
    csv_path=root/'test_stamp'/'triplets.csv'
    if csv_path.is_file():
        h.update(sha(csv_path).encode())
    return h.hexdigest()

def step(path,fn):
    print('\n---',path,'---',flush=True)
    marker=path/'_done.json'
    if marker.exists():
        check(all((path/n).is_file() and (path/n).stat().st_size==size for n,size in read(marker).items()),
              f'Cached outputs missing or changed at {path}. Choose a fresh --out folder.')
        print('Already completed.',flush=True)
        return

    if path.exists():
        path.rename(path.with_name(path.name+'-incomplete-'+str(time.time_ns())))
    path.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    fn()
    gc.collect()
    files={f.relative_to(path).as_posix():f.stat().st_size for f in path.rglob('*') if f.is_file()}
    check(files,'No outputs for '+str(path))
    write_json(marker,files)
    print('Finished in %.1f seconds'%(time.perf_counter()-start),flush=True)

def validation(a):
    dest=a.out/'supervision'
    dest.mkdir()
    report=supervision.analyse(a.out/"models",dest,[0,1,2])
    (dest/'summary.txt').write_text(report,encoding='utf8')
    print('\n'.join(report.splitlines()[:6]))

def match_seeds(root,seed):
    key=f'seed_{seed}'
    g=root/'gallery'/key
    f=root/'fixed'/key
    p,q=read(g/'protocol.json'),read(f/'protocol.json')
    check(p['seed']==q['seed']==seed and p['checkpoints_sha256']['stamp']==q['checkpoints_sha256'],'Checkpoint mismatch')
    check(all(read(d/'status.json')['complete'] for d in (g,f)),'Incomplete test')
    check(len(rows(g/'metrics.csv'))==54 and len(rows(f/'metrics.csv'))==72,'Incomplete panels')
    for ds in ('sop','stamp'):
        for name in ('gallery.csv','queries.csv','identities.csv')+(('cases.csv',) if ds=='stamp' else ()):
            check(sha(g/ds/name)==sha(root/'gallery'/'seed_0'/ds/name),'Test inputs or groups differ across seeds: '+name)
    check(q['manifest_sha256']==read(root/'fixed'/'seed_0'/'protocol.json')['manifest_sha256'],'Fixed manifest differs across seeds')
    for name in ('stamp_coverage.csv','sop_filter.csv'):
        check(sha(root/'sensitivity'/key/name)==sha(root/'sensitivity'/'seed_0'/name),'sensitivity rows differ between seeds')
    report=read(root/'sensitivity'/key/'audit.json')
    check(report['stamp']['unique_queries']==5786 and report['stamp']['represented_ids']==591,'Stamp query set changed')

def compare_inputs(ds,audit):
    ref=REFERENCE['panels'][ds]
    check(all(audit[k]==v for k,v in ref.items()),ds+' test fingerprints differ from the original Evaluation run')
    if ds=='stamp':
        check(audit['cases']==6066 and audit['case_audit']['distinct_cases']==5930,'Legacy Stamp cases differ')

def fixedcheck(a):
    info=read(a.out/'fixed'/'fixed'/'test_protocol.json')
    check(info['manifest_sha256']=='608fa65462f244c7047f792cfabdc1a87cb8d414405b76f0a437e56b35c0266f'
          and info['files']['augmentation_parameters.json']=='470f8b137cc653b6da4ecaafac74ff3c25a823ddc7e209b8d8916ff23b58a2f9',
          'Fixed Stamp files differ. Check Python packages and data before retrying with a fresh --out.')


def prepare(a):
    import torch
    import train_models
    import evaluate_triplets as fixed
    import evaluate_retrieval as gallery
    d=a.out/'preflight'
    d.mkdir()
    device=torch.device(a.device)
    a.preflight=True
    a.seed=0
    for ds in SIZES:
        train_models.run_dataset(a,ds,device,a.models)
        torch.cuda.empty_cache()
    a.preflight=False
    fixed.main(['--root',str(a.root),'--models',str(a.models),'--output',str(a.out/'fixed'),
                '--generate-only','--workers',str(a.workers)],0)
    fixedcheck(a)
    gallery.TRAIN=0
    opts=SimpleNamespace(root=a.root,models=a.models,development=None,workers=a.workers,stamp_query='auto',anchor_side='left')
    for ds in SIZES:
        ids={x['identity_id'] for k in ('training','validation') for x in rows(a.models/'seed_0'/ds/(k+'_ids.csv'))}
        (d/ds).mkdir()
        with torch.inference_mode():
            data,info=gallery.prepare(ds,a.root,ids,d/ds,opts,device)
        compare_inputs(ds,info)
        del data
        gc.collect()
        torch.cuda.empty_cache()
    torch.set_num_threads(1)
    print('Input verification passed.',flush=True)

def all_runs(a):
    import torch, torchvision, PIL
    import train_models
    import evaluate_retrieval as gallery
    import evaluate_triplets as fixed
    import audit_duplicates
    import bootstrap_intervals
    import subgroup_analysis
    import training_dynamics
    root=a.out
    a.models=root/'models'
    a.code_hash=code_signature()
    check(torch.cuda.is_available(),'A CUDA-enabled PyTorch installation is required.')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    info=dict(program_sha256=a.code_hash,gpu=torch.cuda.get_device_name(),input_signature=input_signature(a.root),
              training_seeds=[0,1,2],runs=36,modes=list(MODES),epochs=80,
              torch=str(torch.__version__),numpy=np.__version__,torchvision=str(torchvision.__version__),pillow=PIL.__version__,
              bootstrap_draws=10000,block=a.block)
    print(info['gpu'],flush=True)
    state=root/'run.json'
    if state.exists():
        check(read(state)==info,'Different data, code, or environment. Use a fresh --out directory.')
    else:
        check(not any(p.name!='.lock' for p in root.iterdir()),'Choose an empty output directory.')
        write_json(state,info)
    write(root/'schedule.csv',audit())
    step(root/'preflight',lambda:prepare(a))
    fixedcheck(a)
    if a.check_only:
        return
    a.preflight=False
    device=torch.device(a.device)
    for seed in range(3):
        a.seed=seed
        for ds in SIZES:
            tag=root/'models'/f'seed_{seed}'/ds
            if all((tag/m/'summary.json').is_file() and (tag/m/'last.pt').is_file() for m in MODES):
                continue
            train_models.run_dataset(a,ds,device,a.models)
            gc.collect()
            torch.cuda.empty_cache()
    policies.exposure(root)
    step(root/'supervision',lambda:validation(a))
    base=['--root',str(a.root),'--models',str(root/'models'),'--device',a.device,'--workers',str(a.workers)]
    for i in range(3):
        key=f'seed_{i}'
        g,f,aa,b,c,d=[root/st/key for st in ('gallery','fixed','sensitivity','bootstrap','subgroups','dynamics')]
        step(f,lambda:fixed.main(base+['--output',str(f.parent)],i))
        fixedcheck(a)
        step(g,lambda:gallery.main(base+['--output',str(g.parent),'--block',str(a.block)],i))
        for ds in SIZES:compare_inputs(ds,read(g/ds/'audit.json'))
        step(aa,lambda:audit_duplicates.run(g,aa,a.block,i,a.device))
        match_seeds(root,i)
        common=dict(training_seed=i,device=a.device,draws=10000,retrieval=g,fixed=f)
        step(b,lambda:bootstrap_intervals.run(SimpleNamespace(**common,out=b,review=aa,batch=64,seed=62026,partial=False)))
        step(c,lambda:subgroup_analysis.run(SimpleNamespace(**common,out=c,sensitivity=aa,bootstrap=b,batch=256,seed=63026,fixed_only=False)))
        step(d,lambda:training_dynamics.main(SimpleNamespace(training_seed=i,models=root/'models'/key,bootstrap=b,out=d)))
    step(root/'combined',lambda:aggregate.combine(root,root/'combined'))
    policies.contrast(root)
    aggregate.package(root,False)


def main():
    parser=argparse.ArgumentParser(description="Train and evaluate all allocation policies on Stamp and SOP")
    parser.add_argument('--root',type=Path,default=Path('Dataset'))
    parser.add_argument('--out',type=Path,default=Path('experiment'))
    parser.add_argument('--device',choices=['cuda'],default='cuda')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--block',type=int,default=128)
    parser.add_argument('--check-only',action='store_true',help='Verify image and neighbourhood fingerprints before training')
    parser.add_argument('--schedule-only',action='store_true',help='Check all schedules without loading images or PyTorch')
    a=parser.parse_args()
    if a.schedule_only:
        print(len(audit()),'schedules verified.')
        return
    check(a.workers>0 and a.block>0,'Use positive worker and block counts.')
    check(not a.out.resolve().is_relative_to(a.root.resolve()),'Use a separate output folder.')
    import train_models
    a.out.mkdir(parents=True,exist_ok=True)
    with train_models.lock(a.out):
        all_runs(a)

if __name__=='__main__':
    main()
