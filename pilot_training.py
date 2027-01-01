import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG","4096:8")
import argparse
import csv
import hashlib
import json
import math
from collections import deque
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


def allocate(neighbours, mask, counts, rng):
    n = len(counts)
    neg = np.full((n, 8), -1, np.int32)
    remaining = np.full(n, 8, np.int32)
    for i in rng.permutation(n):
        c = int(counts[i])
        if c:
            choices = neighbours[i]
            free = choices[remaining[choices] > 0]
            if len(free) < c:
                for x in rng.permutation(choices[remaining[choices] == 0]):
                    for owner, slot in np.argwhere(neg == x):
                        alt = neighbours[owner]
                        alt = alt[(remaining[alt] > 0) & ~mask[i,alt]]
                        if len(alt):
                            alt = alt[~np.isin(alt,neg[owner])]
                        if len(alt):
                            y = rng.choice(alt)
                            neg[owner,slot] = y
                            remaining[y] -= 1
                            remaining[x] += 1
                            break
                    free = choices[remaining[choices] > 0]
                    if len(free) >= c:
                        break
                if len(free) < c:
                    return None
            selected = rng.choice(free, c, replace=False)
            neg[i, :c] = selected
            remaining[selected] -= 1
    a, b = np.where(neg < 0)
    neg[a, b] = rng.permutation(np.repeat(np.arange(n), remaining))
    duplicate = (np.diff(np.sort(neg, axis=1), axis=1) == 0).any(1)
    bad = np.flatnonzero(mask[a, neg[a, b]] | (a == neg[a, b]) | duplicate[a])
    for t in bad:
        i, j = a[t], b[t]
        x = neg[i, j]
        if i != x and not mask[i, x] and np.count_nonzero(neg[i] == x) == 1:
            continue
        for u in rng.integers(len(a), size=256):
            p, q = a[u], b[u]
            y = neg[p, q]
            if i != p and i != y and p != x and not mask[i, y] and not mask[p, x] and y not in neg[i] and x not in neg[p]:
                neg[i, j], neg[p, q] = y, x
                break
        else:
            return None
    rng.permuted(neg, axis=1, out=neg)
    return neg


def verify(neg, mask, counts):
    n = len(counts)
    i = np.arange(n)[:, None]
    ensure(neg.shape == (n, 8) and neg.min() >= 0 and neg.max() < n and not (neg == i).any(),
          "Invalid negative identity")
    ensure(np.all(np.diff(np.sort(neg, axis=1), axis=1) > 0), "Repeated negative")
    ensure(np.all(np.bincount(neg.ravel(), minlength=n) == 8), "Exposure mismatch")
    ensure(counts.sum() == 4*n and np.array_equal(mask[i, neg].sum(1), counts), "Allocation mismatch")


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
    k = max(4,round(.05*(n-1)))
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
    def __init__(self, cache, sizes, neighbours, mask, features, seed, stamp, epoch):
        self.cache = cache
        n = len(sizes)
        rng = np.random.default_rng([seed,int(not stamp),epoch])
        gen = np.random.default_rng([seed,int(not stamp),epoch,1])
        counts = np.full(n,4)
        for _ in range(20):
            neg = allocate(neighbours,mask,counts,gen)
            if neg is not None:
                break
        ensure(neg is not None,"Unable to satisfy balanced exposure constraints")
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
        self.near_mean = float(sim[mask[src,neg.ravel()]].mean())
        self.other_mean = float(sim[~mask[src,neg.ravel()]].mean())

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
        stream.close()
    t = torch.cat(stats).cpu().numpy()
    ensure(np.isfinite(t).all(),"Nonfinite training statistics")
    loss,pos,neg = t.T
    active = loss>0
    near = data.near.numpy()
    skipped = len(batches)-(int(opt.state[first].get("step",0))-old)
    ensure(skipped<len(batches),"All optimizer steps skipped")
    return dict(loss=float(loss.mean()),active=float(active.mean()),hard=float((neg>=pos).mean()),
                semi_hard=float(((neg<pos)&active).mean()),positive_cosine=float(pos.mean()),
                negative_cosine=float(neg.mean()),active_near=float(active[near].mean()),
                active_other=float(active[~near].mean()),skipped_updates=skipped)


@torch.inference_mode()
def evaluate(net,cache,labels,stamp,device):
    net.eval()
    def embed(params=None):
        chunks = []
        for i in range(0,len(cache),128):
            x = cache[i:i+128].to(device)
            if params is not None:
                x = augment(x,params[i:i+128].to(device),True)
            else:
                x = x.permute(0,3,1,2).float().div_(127.5).sub_(1)
            chunks.append(F.normalize(net(x).float(),dim=1).cpu())
        return torch.cat(chunks)
    gallery = embed()
    if stamp:
        rng = np.random.default_rng(19871)
        queries = torch.cat([embed(torch.from_numpy(rng.random((len(cache),6),dtype=np.float32))) for _ in range(5)])
        y = labels.repeat(5)
    else:
        queries,y = gallery,labels
    ensure(torch.isfinite(queries).all() and torch.isfinite(gallery).all(),"Nonfinite embeddings")
    gy = labels
    result = []
    for i in range(0,len(queries),256):
        sim = queries[i:i+256] @ gallery.T
        if not stamp:
            sim[:,i:i+len(sim)].fill_diagonal_(-torch.inf)
        order = sim.argsort(dim=1,descending=True,stable=True)
        if not stamp:
            order = order[:,:-1]
        hits = gy[order] == y[i:i+len(sim),None]
        count = hits.sum(1)
        ensure(bool((count > 0).all()), "No validation positive")
        precision = hits.cumsum(1) / torch.arange(1,hits.size(1)+1)
        ap = (precision*hits).sum(1)/count
        apr = (precision*hits*(torch.arange(hits.size(1)) < count[:,None])).sum(1)/count
        result.append(torch.stack([hits[:,:k].any(1).float() for k in (1,5,10)] + [ap,apr],dim=1))
    values = torch.cat(result).numpy()
    return dict(zip(("recall1","recall5","recall10","map","map_at_r"),values.mean(0,dtype=np.float64).tolist())), values, y.numpy()

def stopping(history):
    reference = -1.
    last = 0
    for row in history:
        if row["map"] >= reference+.001-1e-12:
            last,reference = row["epoch"],row["map"]
    return last,history[-1]["epoch"]-last>=20


def pilot(args,name,device):
    stamp = name=="stamp"
    source = Path(args.splits)/name
    rows = read_csv(source/"identities.csv")
    meta = json.loads((source/"summary.json").read_text(encoding="utf-8-sig"))
    ids = [r["identity_id"].replace(chr(92),"/") for r in rows]
    ensure(len(ids)==len(set(ids))==meta["train_identities"] and len(ids)>=10,"Invalid training identities")
    ensure(all(int(r["identity_index"])==i for i,r in enumerate(rows)),"Identity order mismatch")
    paths,valid,held = inventory(args,name,ids,rows,meta)
    sizes = np.array([int(r["image_count"]) for r in rows],dtype=np.int64)
    labels = torch.tensor([j for _,j in valid],dtype=torch.long)
    folder = Path(args.output)/name/f"seed_{args.seed}"
    folder.mkdir(parents=True,exist_ok=True)
    last = folder/"last.pt"
    print(name,len(ids),"training identities",len(held),"validation identities",flush=True)
    if args.preflight:
        return
    ensure(args.resume or not last.exists(),f"{last} exists. Use --resume or another --output")
    print(name,"Building image cache",flush=True)
    cache = cache_images(paths,args.workers)
    val = cache_images([p for p,_ in valid],args.workers)
    print(name,"Computing training neighbourhoods",flush=True)
    neighbours,mask,features = graph(cache,sizes,device)
    config = dict(dataset=name,seed=args.seed,epochs=args.epochs,mode="balanced",initialization="random",
                  network="shufflenet_v2_x0_5",batch=64,dim=128,size=128,margin=.3,lr=.0003,
                  schedule="cosine_100",patience=20,min_delta=.001,monitor="map",interval=5,
                  neighbours=neighbours.shape[1],descriptor="gradient_histogram_rgb_8x8",
                  train_identities=len(ids),validation_identities=len(held),
                  validation="five_fixed_views_to_original" if stamp else "leave_one_out",
                  images=digest(cache.numpy(),val.numpy(),labels.numpy()),graph=digest(neighbours,sizes),
                  identity_hash=digest(np.array(ids+held)),torch=str(torch.__version__),numpy=np.__version__,
                  torchvision=str(torchvision.__version__),device=str(device),amp=device.type=="cuda",
                  script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    spec = folder/"settings.json"
    if spec.exists():
        ensure(json.loads(spec.read_text())==config,"Run configuration changed. Choose another --output")
    save(spec,config)
    save(folder/"validation_ids.csv",[dict(index=i,identity_id=k) for i,k in enumerate(held)])
    atomic(folder/"neighbour_indices.npy",lambda f: np.save(f,neighbours))
    torch.manual_seed(args.seed)
    net = model().to(device)
    if device.type=="cuda":
        net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda",enabled=device.type=="cuda",init_scale=1024.)
    history,checks = [],[]
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=True)
        ensure(state["config"]==config,"Checkpoint mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history,checks = state["history"],state["checks"]
        del state
    else:
        initial,_,_ = evaluate(net,val,labels,stamp,device)
        save(folder/"untrained.json",initial)
        print(name,"Untrained",initial,flush=True)
    stopped = bool(checks and stopping(checks)[1])
    for epoch in range(len(history)+1,args.epochs+1):
        if stopped:
            break
        started = perf_counter()
        torch.manual_seed(args.seed*1000+epoch)
        data = EpochData(cache,sizes,neighbours,mask,features,args.seed,stamp,epoch)
        ensure(all(r["negative_hash"]!=data.hash for r in history),"Repeated assignment")
        lr = opt.param_groups[0]["lr"]
        t = perf_counter()
        stats = train(net,opt,scaler,data,stamp,device,args)
        train_seconds = perf_counter()-t
        sched.step()
        row = dict(epoch=epoch,lr=lr,triplets=len(data.indices),**stats,train_seconds=round(train_seconds,3),
                   similar_share=float(data.near.float().mean()),mean_near=data.near_mean,
                   mean_other=data.other_mean,pair_hash=data.pairs,negative_hash=data.hash)
        if epoch==1 or epoch%5==0 or epoch==args.epochs:
            scores,metrics,y = evaluate(net,val,labels,stamp,device)
            row.update(scores)
            best = not checks or scores["map"]>max(r["map"] for r in checks)
            checks.append(dict(epoch=epoch,**scores))
            significant,stopped = stopping(checks)
            row["epochs_since_improvement"] = epoch-significant
            if best:
                atomic(folder/"best.pt",lambda f: torch.save(dict(model=net.state_dict(),epoch=epoch,
                                                               scores=scores,config=config),f))
                atomic(folder/"best_validation.npz",lambda f: np.savez(f,epoch=epoch,metrics=metrics,labels=y))
        row["epoch_seconds"] = round(perf_counter()-started,3)
        history.append(row)
        state = dict(config=config,model=net.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                     scheduler=sched.state_dict(),history=history,checks=checks)
        atomic(last,lambda f: torch.save(state,f))
        save(folder/"history.csv",history)
        save(folder/"validation.csv",checks)
        print(name,epoch,"loss",round(row["loss"],5),"active",round(row["active"],4),
              "mAP",row.get("map","-"),"seconds",row["epoch_seconds"],flush=True)
    save(folder/"history.csv",history)
    save(folder/"validation.csv",checks)
    best = max(checks,key=lambda x:x["map"])
    summary = dict(dataset=name,seed=args.seed,stop_epoch=len(history),early_stopped=stopped,
                   best_epoch=best["epoch"],best_map=best["map"],best_epoch_recall1=best["recall1"],
                   last_significant_epoch=stopping(checks)[0],skipped_updates=sum(r["skipped_updates"] for r in history),
                   seconds=sum(r["epoch_seconds"] for r in history))
    save(folder/"summary.json",summary)
    print(summary,flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",default="Dataset")
    p.add_argument("--splits",default="splits")
    p.add_argument("--output",default="pilot")
    p.add_argument("--dataset",choices=["both",*ROOTS],default="both")
    p.add_argument("--epochs",type=int,default=100,choices=range(1,101),metavar="1-100")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--preflight",action="store_true")
    args = p.parse_args()
    ensure(args.workers>0 and 0<=args.seed<2**32,"Invalid worker count or seed")
    device = torch.device(args.device)
    ensure(device.type in ("cpu","cuda"),"Choose cpu or cuda")
    if device.type=="cuda":
        torch.cuda.set_device(device.index or 0)
    torch.set_num_threads(2 if device.type=="cpu" else 1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    for name in ROOTS if args.dataset=="both" else [args.dataset]:
        result = pilot(args,name,device)
        if result:
            results.append(result)
            save(Path(args.output)/f"results_{args.dataset}_seed_{args.seed}.csv",results)


if __name__=="__main__":
    main()
