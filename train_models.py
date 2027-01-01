import os
from contextlib import contextmanager
if os.name != "nt":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import csv
import hashlib
import json
import math
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision import models

from allocate_negatives import MODES, MATCHED_POLICIES, BASE_POLICIES, quotas, allocate, verify
from study_reference import SPLITS

EPOCHS = 80
SEEDS = (0,1,2)
METRICS = ("recall1","recall5","recall10","map","map_at_r")
BOOTSTRAPS = 10000
ROOTS = {"stamp": "train_stamp", "sop": "train_SOP"}
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        if path.suffix == ".json":
            json.dump(obj, f, indent=2, default=str, allow_nan=False)
        else:
            keys = list(dict.fromkeys(k for row in obj for k in row))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(obj)
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        writer(f)
    tmp.replace(path)


def inventory(args, name, ids, rows, meta):
    root = Path(args.root) / ROOTS[name]
    if name == "stamp" and not root.is_dir():
        root = Path(args.root) / "Training"
    ensure(root.is_dir(), f"Missing {root}")
    groups = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXT or path.name.startswith("."):
            continue
        label = path.stem if name == "stamp" else path.parent.relative_to(root).as_posix()
        groups.setdefault(label, []).append(path)
    ensure(set(ids) <= groups.keys(), f"Split identities missing in {root}")
    validation = sorted(set(groups).difference(ids))
    ensure(len(validation) == meta["validation_identities"], "Validation identity count mismatch")
    ensure(all(len(groups[i]) == int(r["image_count"]) for i, r in zip(ids, rows)), "Training image count mismatch")
    train = [p for i in ids for p in groups[i]]
    valid = [(p, j) for j, i in enumerate(validation) for p in groups[i]]
    ensure(len(train) == meta["train_images"] and len(valid) == meta["validation_images"], "Split size mismatch")
    ensure(all(len(v) == 1 if name == "stamp" else len(v) >= 2 for v in groups.values()), "Unexpected identity size")
    return train, valid, validation


def decode(path, size):
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
        else:
            im = im.convert("RGB")
        return np.array(im.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def augment(x, params, stamp):
    x = x.permute(0, 3, 1, 2).float().mul_(1/255)
    u, v, w, z, brightness, contrast = params.unbind(1)
    if stamp:
        angle = (u - .5) * (math.pi / 6)
        scale = .84 + .2 * v
        c, s = angle.cos()/scale, angle.sin()/scale
        mat = torch.stack((c, -s, .24*(w-.5), s, c, .24*(z-.5)), 1)
    else:
        scale = .8 + .2*u
        flip = torch.where(v < .5, -scale, scale)
        zero = torch.zeros_like(scale)
        mat = torch.stack((flip, zero, (1-scale)*(2*w-1), zero, scale, (1-scale)*(2*z-1)), 1)
    grid = F.affine_grid(mat.reshape(-1, 2, 3), x.shape, align_corners=False)
    x = F.grid_sample(x.sub_(1), grid, mode="bilinear", padding_mode="zeros", align_corners=False).add_(1)
    x.mul_((.85+.3*brightness).view(-1,1,1,1))
    x.sub_(.5).mul_((.85+.3*contrast).view(-1,1,1,1)).add_(.5).clamp_(0,1)
    return x.sub_(.5).mul_(2)



class BatchStream:
    def __init__(self, data, workers, device):
        self.data = data
        self.workers = workers
        self.device = device
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers else None

    def fetch(self, task):
        x, params = self.data[task]
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                return x.pin_memory(), params.pin_memory()
        return x, params

    def batches(self, tasks):
        if not self.pool:
            yield from map(self.fetch, tasks)
            return
        queue = deque()
        remaining = iter(tasks)
        try:
            for _ in range(min(len(tasks), self.workers)):
                queue.append(self.pool.submit(self.fetch, next(remaining)))
            while queue:
                batch = queue.popleft().result()
                task = next(remaining, None)
                if task is not None:
                    queue.append(self.pool.submit(self.fetch, task))
                yield batch
        finally:
            for job in queue:
                job.cancel()
            for job in queue:
                if not job.cancelled():
                    job.result()

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)


def cache_images(paths, workers):
    cache = torch.empty((len(paths),128,128,3),dtype=torch.uint8)
    array = cache.numpy()
    def load(i):
        array[i] = decode(paths[i],128)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(load, range(len(paths))):
            pass
    return cache


@torch.no_grad()
def graph(cache, sizes, device):
    features = []
    for chunk in cache.split(128):
        x = chunk.to(device).permute(0,3,1,2).float()/255
        gray = .299*x[:,0]+.587*x[:,1]+.114*x[:,2]
        dy,dx = torch.gradient(gray,dim=(1,2))
        magnitude = torch.sqrt(dx.square()+dy.square())
        angle = torch.atan2(dy,dx).remainder(math.pi)*(8/math.pi)
        bins = torch.arange(8,device=device).view(1,8,1,1)
        weight = (1-((angle[:,None]-bins+4).remainder(8)-4).abs()).relu()
        hist = F.avg_pool2d(weight*magnitude[:,None],16)
        hog = F.normalize(hist,dim=1,eps=.003).flatten(1)
        color = F.avg_pool2d(x,16).flatten(1)-.5
        features.append(torch.cat([F.normalize(hog),.5*F.normalize(color)],1).cpu())
    n = len(sizes)
    desc = torch.cat(features)
    sums = torch.zeros((n,desc.size(1)))
    sums.index_add_(0,torch.from_numpy(np.repeat(np.arange(n,dtype=np.int64),sizes)),desc)
    desc = F.normalize(sums,dim=1).to(device)
    k = min(n-1,max(8,round(.05*(n-1))))
    near = []
    for start in range(0,n,256):
        sim = desc[start:start+256] @ desc.T
        sim[:,start:start+len(sim)].fill_diagonal_(-torch.inf)
        near.append(sim.argsort(dim=1,descending=True,stable=True)[:,:k].cpu())
    neighbours = torch.cat(near).numpy().astype(np.int32)
    mask = np.zeros((n,n),dtype=bool)
    mask[np.arange(n)[:,None],neighbours] = True
    ensure(not mask.diagonal().any() and mask.sum()==n*k,"Invalid neighbourhoods")
    return neighbours,mask,desc.cpu().numpy()


class EpochData:
    def __init__(self, cache, sizes, neighbours, mask, features, seed, stamp, epoch, mode):
        self.cache = cache
        n = len(sizes)
        rng = np.random.default_rng([seed,int(not stamp),epoch])
        index = BASE_POLICIES.index(mode.removeprefix('matched_'))
        gen = np.random.default_rng([seed,int(not stamp),epoch,index+1])
        counts=quotas(seed,'stamp' if stamp else 'sop',mode)[epoch-1].astype(np.int64)
        for _ in range(20):
            neg = allocate(neighbours,mask,counts,gen)
            if neg is not None:
                break
        ensure(neg is not None,"Unable to satisfy negative exposure constraints")
        verify(neg,mask,counts)
        offsets = sizes.cumsum()-sizes
        src = np.repeat(np.arange(n),8)
        order = rng.permutation(8*n)
        a = rng.integers(sizes[src])
        p = (a+rng.integers(1,np.maximum(2,sizes[src])))%sizes[src]
        ensure(stamp or (a!=p).all(),"Identical SOP views")
        slots = np.empty(n*8,dtype=np.int64)
        slots[np.argsort(neg.ravel(),kind="stable")] = np.arange(n*8)
        images = offsets[src]+rng.integers(sizes[src])
        idx = np.stack([offsets[src]+a,offsets[src]+p,images[slots]],axis=1)
        params = rng.random((8*n,3,6),dtype=np.float32)
        self.inventory = digest(images,params[:,2])
        self.src = src[order]
        self.negative_ids = neg.ravel()[order]
        self.counts = counts
        params[:,2] = params[slots,2]
        self.indices = torch.from_numpy(idx[order])
        self.params = torch.from_numpy(params[order])
        self.near = torch.from_numpy(mask[src,neg.ravel()][order])
        self.hash = digest(neg)
        self.pairs = digest(idx[order,:2],params[order,:2])
        sim = np.empty(n*8,dtype=np.float32)
        for start in range(0,len(src),2048):
            sl = slice(start,start+2048)
            sim[sl] = np.einsum("ij,ij->i",features[src[sl]],features[neg.ravel()[sl]])
        self.sim = sim[order]

    def __getitem__(self, task):
        i,j = task
        return self.cache.index_select(0,self.indices[i:j].flatten()),self.params[i:j].reshape(-1,6)


def model():
    net = models.shufflenet_v2_x0_5(weights=None)
    width = net.fc.in_features
    net.fc = nn.Identity()
    return nn.Sequential(net,nn.Linear(width,512),nn.ReLU(),nn.Dropout(.15),nn.Linear(512,128))


def train(net,opt,scaler,data,stamp,device,args):
    net.train()
    amp = device.type=="cuda"
    batches = [(i,min(i+64,len(data.indices))) for i in range(0,len(data.indices),64)]
    stream = BatchStream(data,args.workers,device)
    stats = []
    first = next(net.parameters())
    applied = []
    def record(*unused):
        applied.append(len(stats))
    hook = opt.register_step_post_hook(record)
    old = int(opt.state[first].get("step",0))
    try:
        for x,params in stream.batches(batches):
            x = augment(x.to(device,non_blocking=True),params.to(device,non_blocking=True),stamp)
            if amp:
                x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                raw = net(x)
            a,p,n = F.normalize(raw.float(),dim=1).reshape(-1,3,128).unbind(1)
            pos,neg = (a*p).sum(1),(a*n).sum(1)
            losses = F.relu(neg-pos+.30)
            scaler.scale(losses.mean()).backward()
            scaler.step(opt)
            scaler.update()
            stats.append(torch.stack((losses.detach(),pos.detach(),neg.detach()),1))
    finally:
        hook.remove()
        stream.close()
    t = torch.cat(stats).cpu().numpy()
    ensure(np.isfinite(t).all(),"Nonfinite training statistics")
    loss,pos,neg = t.T
    active = loss>0
    near = data.near.numpy()
    skipped = len(batches)-(int(opt.state[first].get("step",0))-old)
    ensure(skipped<len(batches),"All optimizer steps skipped")
    used = np.zeros(len(loss),bool)
    for i in applied:
        lo,hi = batches[i]
        used[lo:hi] = True
    ensure(len(applied)+skipped==len(batches),"Optimizer step count mismatch")
    return t,used,skipped


def gini(x):
    x = np.sort(x.astype(float))
    if x.sum()==0:
        return 0.
    return float(np.dot(2*np.arange(1,len(x)+1)-len(x)-1,x)/(len(x)*x.sum()))


def save_np(path,**arrays):
    atomic(path,lambda f:np.savez_compressed(f,**arrays))


def logging_stats(folder,epoch,data,t,used,skipped):
    near = data.near.numpy()
    loss,pos,neg = t.T
    hard = neg>=pos
    active = loss>0
    semi = active & ~hard
    n = len(data.counts)
    row = dict(epoch=epoch,triplets=len(loss),similar_share=float(near.mean()),
               allocation_variance=float((data.counts/8).var()),negative_hash=data.hash,
               pair_hash=data.pairs,inventory_hash=data.inventory,skipped_updates=skipped,
               skipped_triplets=int((~used).sum()),exposure_min=8,exposure_max=8,repeated_pairs=0)
    row.update({f"count_{i}":int((data.counts==i).sum()) for i in range(9)})
    sums = {}
    baseline = folder.parent/"balanced"/"local"/f"{epoch:03}.npz"
    if folder.name!="balanced":
        with np.load(baseline,allow_pickle=False) as ref:
            rnear,rsim = ref["near"],ref["similarity"]
    for prefix,sel in [("",np.ones(len(near),bool)),("near_",near),("other_",~near)]:
        for key,x in [("loss",loss),("positive_cosine",pos),("negative_cosine",neg),("active",active),
                      ("easy",~active),("semi_hard",semi),("hard",hard)]:
            row[prefix+key] = float(x[sel].mean(dtype=float))
        for key,x in [("active_count",active),("hard_count",hard),("semi_count",semi),
                      ("applied_active",active&used),("seen",used),("loss_sum",loss)]:
            v = np.bincount(data.src[sel],weights=x[sel].astype(float),minlength=n)
            sums[prefix+key] = v.astype(np.float32 if key=="loss_sum" else np.uint8)
        sim = np.sort(data.sim[sel].astype(float))
        row[prefix+"similarity_mean"] = float(sim.mean())
        row[prefix+"similarity_sd"] = float(sim.std())
        for q in (5,25,50,75,95):
            row[prefix+f"similarity_p{q}"] = float(np.percentile(sim,q))
        ks,wd = 0.,0.
        if folder.name!="balanced":
            refsel = rnear if prefix=="near_" else ~rnear if prefix=="other_" else sel
            base = np.sort(rsim[refsel].astype(float))
            ensure(len(sim)==len(base),"Similarity stratum size changed")
            wd = float(np.abs(sim-base).mean())
            x = np.sort(np.concatenate([sim,base]))
            ks = float(np.abs(np.searchsorted(sim,x,'right')-np.searchsorted(base,x,'right')).max()/len(sim))
        row[prefix+"ks_vs_balanced"] = ks
        row[prefix+"wasserstein_vs_balanced"] = wd
    for key in ("active_count","applied_active"):
        v = sums[key]
        row[key+"_coverage"] = float((v>0).mean())
        row[key+"_zero"] = float((v==0).mean())
        row[key+"_variance"] = float(v.var())
        row[key+"_gini"] = gini(v)
    save_np(folder/"local"/f"{epoch:03}.npz",near=near,similarity=data.sim,source=data.src.astype(np.int32),
            negative=data.negative_ids.astype(np.int32),image_indices=data.indices.numpy().astype(np.int32),
            triplet_stats=t,applied=used)
    save_np(folder/"local"/f"id_{epoch:03}.npz",near_count=data.counts.astype(np.uint8),**sums)
    return row


def pack_identities(folder):
    records = defaultdict(list)
    for epoch in range(1,EPOCHS+1):
        with np.load(folder/"local"/f"id_{epoch:03}.npz") as d:
            for key in d.files:
                records[key].append(d[key])
    arrays = {key:np.stack(v) for key,v in records.items()}
    save_np(folder/"identity_epochs.npz",**arrays)
    cum = arrays["active_count"].sum(0)
    return dict(cumulative_active_gini=gini(cum),cumulative_zero_fraction=float((cum==0).mean()),
                cumulative_near_sd=float(arrays["near_count"].sum(0).std()))


def retrieval(queries,gallery,y,gy,stamp,subset=None):
    result = []
    for i in range(0,len(queries),256):
        sim = queries[i:i+256] @ gallery.T
        allow = torch.ones_like(sim,dtype=torch.bool) if subset is None else subset[y[i:i+len(sim)]][:,gy]
        if not stamp:
            allow[:,i:i+len(sim)].fill_diagonal_(False)
        order = sim.masked_fill(~allow,-torch.inf).argsort(dim=1,descending=True,stable=True)
        hits = (gy[order]==y[i:i+len(sim),None]) & allow.gather(1,order)
        count = hits.sum(1)
        ensure(bool((count>0).all()),"No validation positive")
        ranks = torch.arange(1,hits.size(1)+1)
        precision = hits.cumsum(1)/ranks
        ap = (precision*hits).sum(1)/count
        apr = (precision*hits*(ranks<=count[:,None])).sum(1)/count
        result.append(torch.stack([hits[:,:k].any(1).float() for k in (1,5,10)]+[ap,apr],dim=1))
    return torch.cat(result).numpy()


def means(values):
    return dict(zip(METRICS,values.mean(0,dtype=float).tolist()))


@torch.inference_mode()
def evaluate(net,cache,labels,stamp,device,subset=None,folder=None):
    net.eval()
    def embed(params=None,strength=1.):
        chunks = []
        for i in range(0,len(cache),128):
            x = cache[i:i+128].to(device)
            if params is not None:
                v = params[i:i+128].to(device)
                if strength!=1:
                    v = .5+strength*(v-.5)
                x = augment(x,v,True)
                if strength>1:
                    x = F.avg_pool2d(x,3,1,1,count_include_pad=False)
            else:
                x = x.permute(0,3,1,2).float().div_(127.5).sub_(1)
            chunks.append(F.normalize(net(x).float(),dim=1).cpu())
        return torch.cat(chunks)
    gallery = embed()
    if stamp:
        rng = np.random.default_rng(19871)
        params = [torch.from_numpy(rng.random((len(cache),6),dtype=np.float32)) for _ in range(5)]
        def views(strength):
            return torch.cat([embed(v,strength) for v in params])
        queries = views(1.)
        y = labels.repeat(5)
    else:
        queries,y = gallery,labels
    ensure(torch.isfinite(queries).all() and torch.isfinite(gallery).all(),"Nonfinite embeddings")
    values = retrieval(queries,gallery,y,labels,stamp)
    if folder is not None:
        arrays = dict(labels=y.numpy(),metrics=values,metric_names=np.array(METRICS),
                      similar=retrieval(queries,gallery,y,labels,stamp,subset))
        if stamp:
            arrays.update(mild=retrieval(views(.5),gallery,y,labels,True),
                          severe=retrieval(views(1.5),gallery,y,labels,True))
        ensure(all(np.isfinite(v).all() for k,v in arrays.items() if k!="metric_names"),"Invalid metrics")
        save_np(folder/"validation.npz",**arrays)
        save_np(folder/"local"/"embeddings.npz",gallery=gallery.numpy(),queries=queries.numpy(),
                gallery_labels=labels.numpy(),query_labels=y.numpy())
    return means(values)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def signature(net):
    return digest(*(t.detach().cpu().numpy() for t in net.state_dict().values()))


def experiment(args,device,folder,config,cache,val,sizes,labels,neighbours,mask,features,subset,mode):
    stamp = config["dataset"]=="stamp"
    (folder/"local").mkdir(parents=True,exist_ok=True)
    last = folder/"last.pt"
    final = folder/"summary.json"
    key = dict(config=config,seed=args.seed,mode=mode)
    if final.exists():
        ensure(last.exists() and (folder/"validation.npz").exists() and load_json(folder/"run.json")==key,
               f"Incomplete saved run {folder}")
        print("Completed",folder,flush=True)
        return load_json(final)
    if (folder/"run.json").exists():
        ensure(load_json(folder/"run.json")==key,"Incompatible run")
    save(folder/"run.json",key)
    torch.manual_seed(args.seed)
    net = model().to(device)
    if device.type=="cuda":
        net.to(memory_format=torch.channels_last)
    init = signature(net)
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda",enabled=device.type=="cuda",init_scale=1024.)
    history = []
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=True)
        ensure(state["key"]==key and state["initial_hash"]==init,"Checkpoint mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        del state
        print("Resuming",folder,len(history),flush=True)
    ref = read_csv(folder.parent/"balanced"/"history.csv") if mode!="balanced" else None
    if ref:
        ensure(len(ref)==80 and all(r["pair_hash"]==ref[j]["pair_hash"] and r["inventory_hash"]==ref[j]["inventory_hash"] for j,r in enumerate(history)),"Saved history mismatch")
        ensure(load_json(folder.parent/"balanced"/"summary.json")["initial_hash"]==init,"Initialization mismatch")
    if not history and mode=="balanced":
        save(folder.parent/"untrained.json",evaluate(net,val,labels,stamp,device))
    for epoch in range(len(history)+1,EPOCHS+1):
        t0 = perf_counter()
        torch.manual_seed(args.seed*1000+epoch)
        data = EpochData(cache,sizes,neighbours,mask,features,args.seed,stamp,epoch,mode)
        ensure(all(row["negative_hash"]!=data.hash for row in history),"Repeated negative assignment")
        if ref:
            r = ref[epoch-1]
            ensure(r["pair_hash"]==data.pairs and r["inventory_hash"]==data.inventory,"Unmatched training images")
        lr = opt.param_groups[0]["lr"]
        if ref:
            ensure(abs(lr-float(ref[epoch-1]["lr"]))<1e-14,"Learning rate changed")
        start = perf_counter()
        t,used,skipped = train(net,opt,scaler,data,stamp,device,args)
        timing = perf_counter()-start
        sched.step()
        row = logging_stats(folder,epoch,data,t,used,skipped)
        row.update(lr=lr,train_seconds=round(timing,4))
        if epoch==1 or epoch%5==0 or epoch==EPOCHS:
            row.update(evaluate(net,val,labels,stamp,device,subset,folder if epoch==EPOCHS else None))
        row["epoch_seconds"] = round(perf_counter()-t0,4)
        history.append(row)
        state = dict(key=key,epoch=epoch,initial_hash=init,model=net.state_dict(),optimizer=opt.state_dict(),
                     scheduler=sched.state_dict(),scaler=scaler.state_dict(),history=history)
        atomic(last,lambda f:torch.save(state,f))
        save(folder/"history.csv",history)
        print(config["dataset"],args.seed,mode,epoch,"loss",round(row["loss"],5),
              "mAP",row.get("map","-"),"skips",skipped,"seconds",row["epoch_seconds"],flush=True)
    ensure(len(history)==EPOCHS and (folder/"validation.npz").exists(),"Missing final evaluation")
    save(folder/"history.csv",history)
    scores = {k:history[-1][k] for k in METRICS}
    summary = dict(dataset=config["dataset"],seed=args.seed,mode=mode,epoch=EPOCHS,
                   initial_hash=init,seconds=sum(h["epoch_seconds"] for h in history),
                   skipped_updates=sum(h["skipped_updates"] for h in history),
                   best_validation_epoch=max((h for h in history if "map" in h),key=lambda h:h["map"])["epoch"],
                   **scores,**pack_identities(folder))
    if mode in MATCHED_POLICIES or mode=='balanced':
        ensure(summary['cumulative_near_sd']==0,'Cumulative quotas failed')
    with np.load(folder/'identity_epochs.npz',allow_pickle=False) as z:
        ensure(np.array_equal(z['near_count'],quotas(args.seed,config['dataset'],mode)),'Stored quotas differ')
    save(final,summary)
    return summary


def split(args,name,device):
    home=SPLITS/name
    train=read_csv(home/'identities.csv')
    val=read_csv(home/'validation.csv')
    ids=[x['identity_id'] for x in train]
    sizes=np.array([int(x['image_count']) for x in train],dtype=np.int64)
    meta=dict(validation_identities=len(val),train_images=int(sizes.sum()),validation_images=sum(int(x['image_count']) for x in val))
    paths,valid,held=inventory(args,name,ids,[dict(image_count=n) for n in sizes],meta)
    ensure(held==[x['identity_id'] for x in val],'Original validation identities changed')
    labels=torch.tensor([j for _,j in valid],dtype=torch.long)
    return paths,valid,sizes,labels,ids,held


def run_dataset(args,name,device,base):
    paths,valid,sizes,labels,ids,held = split(args,name,device)
    folder = base/f"seed_{args.seed}"/name
    folder.mkdir(parents=True,exist_ok=True)
    print(name,len(ids),"training identities",len(held),"validation identities",flush=True)
    print(name,"Caching images and constructing neighbourhoods",flush=True)
    cache = cache_images(paths,args.workers)
    val = cache_images([p for p,_ in valid],args.workers)
    neighbours,mask,features = graph(cache,sizes,device)
    vn = np.bincount(labels.numpy())
    vnb,_,vf = graph(val,vn,device)
    vnb = vnb[:,:max(1,round(.05*(len(held)-1)))]
    density = np.einsum("ij,ikj->i",vf,vf[vnb])/vnb.shape[1]
    bins = np.argsort(np.argsort(density,kind="stable"),kind="stable")*3//len(held)
    subset = torch.eye(len(held),dtype=torch.bool)
    subset[torch.arange(len(held))[:,None],torch.from_numpy(vnb.astype(np.int64))] = True
    config = dict(dataset=name,epochs=EPOCHS,initialization="random",network="shufflenet_v2_x0_5",
                  batch=64,dim=128,size=128,margin=.3,optimizer="AdamW",weight_decay=.0001,lr=.0003,
                  schedule="cosine_100",eta_min=1e-6,interval=5,selection="fixed_final_epoch",
                  neighbours=neighbours.shape[1],descriptor="gradient_histogram_rgb_8x8",
                  validation_neighbours=vnb.shape[1],validation_graph=digest(vnb,bins),
                  train_identities=len(ids),validation_identities=len(held),
                  validation="five_fixed_views_to_original" if name=="stamp" else "leave_one_out",
                  images=digest(cache.numpy(),val.numpy(),labels.numpy()),graph=digest(neighbours,sizes),
                  identity_hash=digest(np.array(ids+held)),torch=str(torch.__version__),numpy=np.__version__,
                  torchvision=str(torchvision.__version__),device=str(device),amp=device.type=="cuda",
                  cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG","default"),bootstrap_draws=BOOTSTRAPS,
                  script=args.code_hash)
    expected=load_json(SPLITS/name/'summary.json')
    for k in ('images','identity_hash','graph','validation_graph','neighbours','descriptor','train_identities','validation_identities'):
        ensure(config[k]==expected[k],f"{name} does not reproduce {k}. Check files, device and installed versions.")
    spec = base/f"{name}_protocol.json"
    if spec.exists():
        ensure(load_json(spec)==config,"Different data, graph or protocol. Choose a separate output folder.")
    else:
        save(spec,config)
    if (folder/"settings.json").exists():
        ensure(load_json(folder/"settings.json")==config,"Run metadata mismatch")
    else:
        save(folder/"settings.json",config)
    save(folder/"training_ids.csv",[dict(index=i,identity_id=k,images=int(sizes[i])) for i,k in enumerate(ids)])
    save(folder/"validation_ids.csv",[dict(index=i,identity_id=k,images=int(vn[i]),density=float(density[i]),
        density_group=("low","medium","high")[bins[i]]) for i,k in enumerate(held)])
    save(folder/"validation_images.csv",[dict(index=i,identity_index=j,path=str(p)) for i,(p,j) in enumerate(valid)])
    save(folder/"training_images.csv",[dict(index=i,path=str(p)) for i,p in enumerate(paths)])
    atomic(folder/"neighbours.npy",lambda f:np.save(f,neighbours))
    save_np(folder/"validation_neighbours.npz",indices=vnb)
    if args.preflight:
        return
    for mode in MODES:
        experiment(args,device,folder/mode,config,cache,val,sizes,labels,neighbours,mask,features,subset,mode)
        if device.type=="cuda":
            torch.cuda.empty_cache()


@contextmanager
def lock(base):
    with (base/".lock").open("a+b") as f:
        if f.tell()==0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("experiment is already running in this output directory") from exc
        yield
