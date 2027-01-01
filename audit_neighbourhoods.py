import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
from datetime import datetime
from collections import Counter
import zipfile
if os.name != "nt":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.nn import functional as F
from allocate_negatives import audit, quotas, SIZES, MODES
from train_models import EpochData, graph, split, model, signature, read_csv, cache_images, save, digest, ensure, SEEDS

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

@torch.no_grad()
def network_graph(cache,sizes,device,expected):

    torch.manual_seed(0)
    net=model().to(device).to(memory_format=torch.channels_last)
    ensure(signature(net)==expected,'Initial weights differ from seed 0. Use the experiment environment.')
    encoder=net[0].eval()
    vectors=[]
    for chunk in cache.split(128):
        x=chunk.to(device).permute(0,3,1,2).float().div_(127.5).sub_(1)
        vectors.append(F.normalize(encoder(x),dim=1).cpu())
    feats=torch.cat(vectors)
    n=len(sizes)
    sums=torch.zeros((n,feats.shape[1]))
    sums.index_add_(0,torch.from_numpy(np.repeat(np.arange(n,dtype=np.int64),sizes)),feats)
    desc=F.normalize(sums,dim=1).to(device)
    ensure(torch.isfinite(desc).all() and (desc.norm(dim=1)>.99).all(),'Degenerate initial backbone features')
    k=round(.05*(n-1))
    chunks=[]
    for i in range(0,n,256):
        scores=desc[i:i+256]@desc.T
        scores[:,i:i+len(scores)].fill_diagonal_(-torch.inf)
        chunks.append(scores.argsort(dim=1,descending=True,stable=True)[:,:k].cpu())
    nb=torch.cat(chunks).numpy().astype(np.int32)
    mask=np.zeros((n,n),bool)
    mask[np.arange(n)[:,None],nb]=True
    ensure(not mask.diagonal().any() and mask.sum()==n*k,'Bad encoder graph')
    return nb,mask,desc.cpu().numpy()

def describe(folder,ds,ids,sizes,nb,z,ref):
    folder.mkdir(parents=True)
    n,k=nb.shape
    prefix=np.array([i.split('_' if ds=='stamp' else '/')[0] for i in ids])
    total=Counter(prefix)
    possible=np.array([total[p]-1 for p in prefix])
    hits=(prefix[nb]==prefix[:,None]).sum(1)
    valid=possible>0
    incoming=np.bincount(nb.ravel(),minlength=n)
    sim=np.empty(nb.shape,np.float32)
    for i in range(0,n,16):
        sim[i:i+16]=np.einsum('ij,ikj->ik',z[i:i+16],z[nb[i:i+16]])
    np.save(folder/'neighbour_indices.npy',nb)
    np.save(folder/'neighbour_similarities.npy',sim)
    save(folder/'identities.csv',[dict(index=i,identity_id=x,images=int(sizes[i]),incoming=int(incoming[i]),
        first_neighbour=ids[nb[i,0]],same_group_available=int(possible[i]),same_group_found=int(hits[i]))
        for i,x in enumerate(ids)])
    save(folder/'top10.csv',[dict(identity_id=x,rank=j+1,neighbour=ids[nb[i,j]],cosine=float(sim[i,j]))
        for i,x in enumerate(ids) for j in range(min(10,k))])
    summary=dict(dataset=ds,identities=n,images=int(sizes.sum()),k=k,graph=digest(nb,sizes),
        group_proxy='filename prefix' if ds=='stamp' else 'product category',
        eligible=int(valid.sum()),group_macro_recall=float(np.mean(hits[valid]/possible[valid])),
        random_expected_recall=k/(n-1),within_group_share=float(hits.sum()/(n*k)),
        random_expected_share=float(possible.mean()/(n-1)),incoming_min=int(incoming.min()),
        incoming_max=int(incoming.max()),incoming_median=float(np.median(incoming)),
        mean_first_cosine=float(sim[:,0].mean()),mean_last_cosine=float(sim[:,-1].mean()),
        overlap_with_training_graph=float(ref[np.arange(n)[:,None],nb].mean()))
    save(folder/'summary.json',summary)
    print(ds,folder.parent.name,'group recall %.2f%%'%(summary['group_macro_recall']*100),flush=True)

def distances(x,y):
    p,q=np.sort(x),np.sort(y)
    v=np.concatenate([p,q])
    return float(np.max(np.abs(np.searchsorted(p,v,'right')-np.searchsorted(q,v,'right')))/len(x)),float(np.abs(p-q).mean())

def replay(a,ds,folder,sizes,nb,mask,z,primary):
    folder.mkdir(parents=True)
    records=[]
    modes=MODES
    for seed in SEEDS:
        logs={}
        if primary:
            for mode in modes:
                home=a.models
                f=home/f'seed_{seed}'/ds/mode/'history.csv'
                logs[mode]=read_csv(f)
                ensure(len(logs[mode])==80,'Incomplete history: '+str(f))
                for epoch,h in enumerate(logs[mode],1):
                    counts=quotas(seed,ds,mode)[epoch-1]
                    ensure(int(h['epoch'])==epoch and int(h['exposure_min'])==int(h['exposure_max'])==8 and
                        int(h['repeated_pairs'])==0 and float(h['similar_share'])==.5 and
                        [int(h['count_'+str(j)]) for j in range(9)]==np.bincount(counts,minlength=9).tolist(),
                        'Inconsistent historical assignment counts: '+str(f))
        for epoch in (range(1,81) if primary and a.all_epochs else [1]):
            if epoch==1 or epoch%10==0:print('Assignments',ds,folder.parent.name,'seed',seed,'epoch',epoch,flush=True)
            for mode in modes:
                x=EpochData(None,sizes,nb,mask,z,seed,ds=='stamp',epoch,mode)
                if mode=='balanced':
                    ref=(x.pairs,x.inventory)
                    base=x.sim
                    base_near=x.near.numpy()
                ensure((x.pairs,x.inventory)==ref,'Anchor pairs or negative inventory changed')
                if primary:
                    h=logs[mode][epoch-1]
                    ensure((x.hash,x.pairs,x.inventory)==(h['negative_hash'],h['pair_hash'],h['inventory_hash']),
                           f'Assignment mismatch: {ds}, seed {seed}, {mode}, epoch {epoch}')
                near=x.near.numpy()
                r=dict(dataset=ds,seed=seed,epoch=epoch,mode=mode,triplets=len(near),
                    similar_share=float(near.mean()),allocation_variance=float((x.counts/8).var()),
                    exposure_min=int(np.bincount(x.negative_ids).min()),exposure_max=int(np.bincount(x.negative_ids).max()),
                    repeated_pairs=0,negative_hash=x.hash,pair_hash=x.pairs,inventory_hash=x.inventory,
                    verified_against_history=primary)
                for key,v,w in [('overall',x.sim,base),('near',x.sim[near],base[base_near]),('other',x.sim[~near],base[~base_near])]:
                    r[key+'_mean']=float(v.mean())
                    r[key+'_ks'],r[key+'_wasserstein']=distances(v,w) if mode!='balanced' else (0.,0.)
                records.append(r)
    save(folder/'assignment_audit.csv',records)
    save(folder/'summary.json',dict(dataset=ds,assignments=len(records),all_constraints_passed=True,
         history_rows_checked=1440 if primary else 0,hash_matches=len(records) if primary else 0,
         max_overall_ks=max(r['overall_ks'] for r in records)))

def run(a,ds,out):
    device=torch.device('cuda')
    home=a.models/'seed_0'/ds
    cfg=read(home/'settings.json')
    ensure(cfg['descriptor']=='gradient_histogram_rgb_8x8' and cfg['network']=='shufflenet_v2_x0_5','Unexpected settings')
    for i in SEEDS:
        for parent in [a.models]:
            ensure(read(parent/f'seed_{i}'/ds/'settings.json')==cfg,'Settings mismatch in '+str(parent))
    print('Split',ds,'loading development images...',flush=True)
    paths,valid,sizes,labels,ids,held=split(a,ds,device)
    ensure(digest(np.array(ids+held))==cfg['identity_hash'],'Identity split changed')
    cache=cache_images(paths,a.workers)
    val=cache_images([p for p,_ in valid],a.workers)
    ensure(digest(cache.numpy(),val.numpy(),labels.numpy())==cfg['images'],'Development images changed')
    del val
    nb,mask,z=graph(cache,sizes,device)
    ensure(digest(nb,sizes)==cfg['graph'],'experiment graph differs. Use the original GPU and software versions.')
    root=out/'training_graph'
    describe(root/ds/'neighbourhoods',ds,ids,sizes,nb,z,mask)
    replay(a,ds,root/ds/'assignments',sizes,nb,mask,z,True)
    if not a.training_graph_only:
        root=out/'shufflenet_initial'
        init=read(home/'balanced'/'summary.json')['initial_hash']
        alt,am,az=network_graph(cache,sizes,device,init)
        describe(root/ds/'neighbourhoods',ds,ids,sizes,alt,az,mask)
        try:
            replay(a,ds,root/ds/'assignments',sizes,alt,am,az,False)
        except ValueError as err:
            if 'Unable to satisfy negative exposure constraints' not in str(err):
                raise
            print('WARNING: auxiliary ShuffleNet allocation failed. Keeping the verified experiment audit.',flush=True)
            save(root/ds/'assignments'/'summary.json',dict(dataset=ds,all_constraints_passed=False,reason=str(err)))
    print('Completed',ds,flush=True)

def package(out):
    archive=out/'audit_summary.zip'
    files=[p for p in sorted(out.rglob('*')) if p.is_file() and p.suffix in ('.json','.csv','.txt') and p.name!='top10.csv']
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        ensure(z.testzip() is None and len(z.namelist())==len(files),'Invalid review ZIP')
    print('Verified:',archive.resolve())

def main():
    p=argparse.ArgumentParser(description="Verify training assignments and compare neighbourhood representations")
    p.add_argument('--root',type=Path,default=Path('Dataset'))
    p.add_argument('--models',type=Path,default=Path('experiment/models'))
    p.add_argument('--device',choices=['cuda'],default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--all-epochs',action='store_true',help='Reconstruct every historical assignment instead of replaying epoch 1 only')
    p.add_argument('--training-graph-only',action='store_true',help='Skip separate untrained encoder sensitivity check')
    a=p.parse_args()
    a.seed=0
    ensure(a.workers>0 and torch.cuda.is_available(),'CUDA and positive worker count required')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for ds in SIZES:
        for i in SEEDS:
            for mode in MODES:
                base=a.models
                f=base/f'seed_{i}'/ds/mode/'history.csv'
                ensure(f.is_file(),'Missing local training history: '+str(f))
    out=Path('neighbourhood_audit')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    print('Output:',out.resolve(),flush=True)
    start=perf_counter()
    save(out/'schedules.csv',audit())
    for ds in SIZES:
        run(a,ds,out)
        torch.cuda.empty_cache()
    auxiliary_ok=None if a.training_graph_only else all(read(out/'shufflenet_initial'/ds/'assignments'/'summary.json')['all_constraints_passed'] for ds in SIZES)
    save(out/'protocol.json',dict(training_graph_completed=True,secondary_passed=auxiliary_ok,seconds=perf_counter()-start,gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),torchvision=str(torchvision.__version__),numpy=np.__version__,
        program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seeds=SEEDS,modes=MODES,training_graph='experiment frozen gradient histogram and RGB descriptor, nearest 5 percent',
        history_count_checks=2880,training_graph_hash_replays=2880 if a.all_epochs else 36,
        secondary_graph=None if a.training_graph_only else 'Untrained seed 0 ShuffleNetV2 x0.5 before projection, nearest 5 percent. Epoch 1 only. No historical model trained with this graph.',
        group_labels='Filename prefix for Stamp and category for SOP. Proxy diagnostics only.',
        scope='Training identities only for graph construction. Held-out validation images checked only for provenance. No test inputs or training.'))
    package(out)
if __name__=='__main__':main()
