import argparse
import itertools
import shutil
import tempfile
import csv
import hashlib
import json
import math
import re
import time
import platform
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision import models
from PIL import Image, ImageOps, __version__ as pillow_version

EPOCHS = 80
from allocate_negatives import MODES
N = 627
TARGET = 13000
LIMIT = 15000
PAIR_SEED = 0
VIEW_SEED = 19872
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

def model():
    net = models.shufflenet_v2_x0_5(weights=None)
    width = net.fc.in_features
    net.fc = nn.Identity()
    return nn.Sequential(net,nn.Linear(width,512),nn.ReLU(),nn.Dropout(.15),nn.Linear(512,128))


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def images(root):
    ensure(root.is_dir(), f"Missing folder {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT and not p.name.startswith("."))


def archive(path, **data):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(path)


def checkpoint(base, dataset, mode, cfg):
    f = base/dataset/mode/"last.pt"
    ensure(f.is_file(), f"Missing {f}")
    state = torch.load(f, map_location="cpu", weights_only=True)
    ensure(state["key"] == dict(config=cfg, seed=TRAIN, mode=mode), f"Wrong checkpoint {f}")
    ensure(state["epoch"] == EPOCHS and [r["epoch"] for r in state["history"]] == list(range(1,EPOCHS+1)), f"Incomplete checkpoint {f}")
    recorded = read_csv(f.parent/"history.csv")
    ensure(len(recorded)==len(state["history"]) and all(all(a[k]==b[k] for k in ("negative_hash","pair_hash","inventory_hash")) for a,b in zip(recorded,state["history"])),f"History mismatch {f}")
    ensure(state["initial_hash"]==read(f.parent/"summary.json")["initial_hash"],f"Initial weights mismatch {f}")
    net = model()
    net.load_state_dict(state["model"], strict=True)
    ensure(all(torch.isfinite(v).all() for v in net.state_dict().values()), f"Nonfinite model {f}")
    signature = (state["initial_hash"], [(r["pair_hash"], r["inventory_hash"]) for r in state["history"]])
    return net.eval(), signature


def verify(base, d):
    cfg = read(base/d/"settings.json")
    expected = dict(dataset=d, initialization="random", epochs=EPOCHS, selection="fixed_final_epoch",
                    network="shufflenet_v2_x0_5", dim=128, size=128, descriptor="gradient_histogram_rgb_8x8")
    ensure(all(cfg[k] == v for k,v in expected.items()), f"Incompatible settings for {d}")
    hashes = {}
    for mode in MODES:
        _, sig = checkpoint(base, d, mode, cfg)
        if mode == MODES[0]:
            ref = sig
        ensure(sig == ref, "Unmatched initialization or training pairs")
        hashes[mode] = hashlib.sha256((base/d/mode/"last.pt").read_bytes()).hexdigest()
    ids = [r["identity_id"] for name in ("training","validation") for r in read_csv(base/d/(name+"_ids.csv"))]
    ensure(digest(np.array(ids)) == cfg["identity_hash"], "Incorrect development split")
    return cfg, hashes, set(ids)


def stamp_development(args):
    base = args.models/f"seed_{TRAIN}"/"stamp"
    cfg = read(base/"settings.json")
    items = [(r["identity_id"],split) for split in ("training","validation")
             for r in read_csv(base/(split+"_ids.csv"))]
    roots = [args.development] if args.development else [args.root/"train_stamp",args.root/"Training"]
    for root in roots:
        if not root.is_dir():
            continue
        index = defaultdict(list)
        for f in images(root):
            index[f.stem].append(f)
        if any(len(index[key])!=1 for key,_ in items):
            continue
        fingerprint = hashlib.sha256()
        known = defaultdict(list)
        def load_image(path):
            return decode(path,128)
        with ThreadPoolExecutor(args.workers) as pool:
            files = [index[key][0] for key,_ in items]
            for (key,split),arr in zip(items,pool.map(load_image,files)):
                fingerprint.update(arr.tobytes())
                known[digest(arr)].append((key,split))
        fingerprint.update(np.arange(sum(split=="validation" for key,split in items),dtype=np.int64).tobytes())
        if fingerprint.hexdigest()==cfg["images"]:
            return known,root
    raise ValueError("Cannot reproduce the training Stamp development inputs. Use --development with the original folder of 6063 images.")


def embed(net, array, device, batch, params=None, strength=1.):
    chunks = []
    for i in range(0,len(array),batch):
        x = torch.from_numpy(array[i:i+batch]).to(device)
        if params is None:
            x = x.permute(0,3,1,2).float().div_(127.5).sub_(1)
        else:
            v = torch.from_numpy(params[i:i+batch]).to(device)
            x = augment(x,.5+strength*(v-.5),True)
            if strength>1:
                x = F.avg_pool2d(x,3,1,1,count_include_pad=False)
        chunks.append(F.normalize(net(x).float(),dim=1))
    z = torch.cat(chunks)
    ensure(torch.isfinite(z).all() and (z.norm(dim=1)>.99).all(), "Invalid embeddings")
    return z


def pair_metrics(p,n):
    scores = np.r_[p,n]
    target = np.r_[np.ones(len(p)),np.zeros(len(n))]
    order = np.argsort(-scores,kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])),len(scores)-1]
    tp = target[order].cumsum()[ends]
    fp = ends+1-tp
    ap = np.sum(np.diff(np.r_[0,tp]) * tp/(tp+fp))/len(p)
    far = np.r_[0,fp/len(n)]
    frr = np.r_[1,1-tp/len(p)]
    j = np.flatnonzero(far>=frr)[0]
    gap = far-frr
    weight = -gap[j-1]/(gap[j]-gap[j-1])
    eer = far[j-1]+weight*(far[j]-far[j-1])
    return dict(pooled_ap=float(ap),eer=float(eer),ties=int((p==n).sum()),mean_margin=float((p-n).mean()))


SHAPES = ("circle","rectangle","triangle")


RANGES = {"circle":[1,12],"triangle":[101,112],"rectangle":[201,212]}


def natural(key):
    ensure(re.fullmatch(r"[0-9]+(?:_[0-9]+)*",key) is not None,f"Unexpected gallery ID {key}")
    return tuple(int(x) for x in key.split("_"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def shape_for(g):
    for name,(lo,hi) in RANGES.items():
        if lo<=int(g)<=hi:
            return name
    raise ValueError(f"Base {g} outside the supplied test ranges")


def choose(edges,count,n,seed):
    ensure(0<count<=len(edges),f"Cannot select {count} of {len(edges)} eligible pairs")
    if count==len(edges):
        return sorted(edges)
    rng = np.random.default_rng([PAIR_SEED,seed])
    neighbours = [set() for _ in range(n)]
    for a,b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    degree = np.zeros(n,dtype=int)
    selected = []
    for _ in range(count):
        candidates = np.array([i for i in range(n) if neighbours[i]],dtype=int)
        a = int(rng.choice(candidates[degree[candidates]==degree[candidates].min()]))
        eligible = np.array(sorted(neighbours[a]),dtype=int)
        b = int(rng.choice(eligible[degree[eligible]==degree[eligible].min()]))
        selected.append((min(a,b),max(a,b)))
        neighbours[a].remove(b)
        neighbours[b].remove(a)
        degree[[a,b]] += 1
    return sorted(selected)


def schedule(bases,shapes,folder,ids):
    pools = {"hard":[],"moderate":[]}
    for a,b in itertools.combinations(range(len(bases)),2):
        if shapes[a]==shapes[b]:
            pools["hard" if bases[a]==bases[b] else "moderate"].append((a,b))
    eligible = {k:2*len(pool) for k,pool in pools.items()}
    hard_count = eligible["hard"]
    BUDGET = min(LIMIT,max(TARGET,hard_count+2*len(ids)))
    ensure(hard_count%2==0 and 0<hard_count<=LIMIT,f"{hard_count} directed hard pairs cannot fit the 15000 cap. No pairs were dropped.")
    pairs = []
    audit = []
    for seed,(name,edges) in enumerate(pools.items(),1):
        count = hard_count if name=="hard" else BUDGET-hard_count
        selected = choose(edges,count//2,len(bases),seed) if count else []
        keep = set(selected)
        for a,b in selected:
            pairs.extend([(a,b,name),(b,a,name)])
        audit.extend(dict(first=ids[a],second=ids[b],difficulty=name,selected=int((a,b) in keep)) for a,b in edges)
    save(folder/"eligible_pairs.csv",audit)
    ensure(len(pairs)==BUDGET and len(set(pairs))==BUDGET,"Incorrect pair count")
    ensure(len({a for a,b,k in pairs})==len(bases),"Missing anchors")
    return pairs,eligible


def positives(folder,px,ids):
    rng = np.random.default_rng(VIEW_SEED)
    banned = {digest(x) for x in px}
    records,views = [],[]
    (folder/"positives").mkdir()
    params = rng.random((len(ids),6),dtype=np.float32)
    def generate(x,v):
        z = augment(torch.from_numpy(x),torch.from_numpy(v),True)
        return ((z+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).contiguous().numpy()
    batch = np.concatenate([generate(px[i:i+64],params[i:i+64]) for i in range(0,len(ids),64)])
    for i,key in enumerate(ids):
        arr = batch[i]
        tries = 0
        while digest(arr) in banned:
            tries += 1
            ensure(tries<=128,f"Cannot create a unique positive for {key}")
            params[i] = rng.random(6,dtype=np.float32)
            arr = generate(px[i:i+1],params[i:i+1])[0]
        banned.add(digest(arr))
        v = params[i].astype(float)
        rel = f"positives/{i:04d}.png"
        Image.fromarray(arr).save(folder/rel)
        records.append(dict(index=i,identity=key,path=rel,input_hash=digest(arr),parameters=v.tolist(),attempt=tries+1,
            grid_angle_degrees=(v[0]-.5)*30,scale=.84+.2*v[1],grid_dx=.24*(v[2]-.5),grid_dy=.24*(v[3]-.5),
            brightness=.85+.3*v[4],contrast=.85+.3*v[5]))
        views.append(arr)
    save(folder/"augmentation_parameters.json",dict(seed=VIEW_SEED,views=records))
    return np.stack(views)


def create(folder,paths,root,ids,bases,shapes,px):
    pairs,eligible = schedule(bases,shapes,folder,ids)
    positives(folder,px,ids)
    nb,_,desc = graph(torch.from_numpy(px),np.ones(len(ids),dtype=np.int64),torch.device("cpu"))
    neighbours = nb[:,:round(.05*(len(ids)-1))]
    similarity = desc @ desc.T
    density = np.take_along_axis(similarity,neighbours,axis=1).mean(1)
    bins = np.argsort(np.argsort(density,kind="stable"),kind="stable")*3//len(ids)
    archive(folder/"neighbours.npz",indices=neighbours,density=density,density_group=bins)
    counts = Counter((a,k) for a,b,k in pairs)
    rows = []
    for i,key in enumerate(ids):
        rows.append(dict(index=i,identity_id=key,base_id=bases[i],shape=shapes[i],path=paths[i].relative_to(root).as_posix(),
            positive=f"positives/{i:04d}.png",input_hash=digest(px[i]),hard=counts[i,"hard"],moderate=counts[i,"moderate"],
            density=float(density[i]),density_group=("low","medium","high")[bins[i]]))
    save(folder/"identities.csv",rows)
    triplets = []
    for i,(a,b,k) in enumerate(pairs):
        triplets.append(dict(triplet_id=i,pair_id=i//2,reverse_id=i^1,difficulty=k,anchor_index=a,negative_index=b,
            anchor_id=ids[a],positive_id=ids[a],negative_id=ids[b],anchor_group=bases[a],negative_group=bases[b],
            shape=shapes[a],anchor=rows[a]["path"],positive=rows[a]["positive"],negative=rows[b]["path"],
            descriptor_cosine=float(similarity[a,b])))
    save(folder/"test_triplets.csv",triplets)
    files = {f.name:sha(f) for f in folder.iterdir() if f.is_file()}
    save(folder/"test_protocol.json",dict(version=1,dataset="stamp",supplementary=True,training_seed=0,epoch=EPOCHS,
        sampling_seed=PAIR_SEED,augmentation_seed=VIEW_SEED,identities=len(ids),base_groups=len(set(bases)),
        shapes=dict(Counter(shapes)),triplets=len(pairs),unordered_pairs=len(pairs)//2,eligible_directions=eligible,shape_ranges=RANGES,target=TARGET,limit=LIMIT,budget_rule="min(15000, max(13000, all hard directions + 2 per design))",
        counts=dict(Counter(k for a,b,k in pairs)),hard="Every ordered pair of distinct designs with identical base ID before underscore",
        moderate="Different bases, same outline",selection="All hard pairs. For moderate pairs choose an eligible minimum-degree anchor then an eligible minimum-degree partner with seeded random ties. Include both directions without replacement.",
        difficulty="Structural strata, not measured difficulty",positive="One fixed synthetic view per original, training Stamp transform on CPU, rounded to uint8 RGB PNG",
        reference="Original 128x128 RGB image is anchor, augmented copy is positive, other original is negative",
        paths="Original paths relative to gallery. Positive paths relative to this manifest.",
        manifest_sha256=files["test_triplets.csv"],files=files))


def validate(folder,root,paths,ids,bases,shapes,px):
    meta = read(folder/"test_protocol.json")
    ensure(meta["version"]==1 and meta["epoch"]==EPOCHS and meta["shape_ranges"]==RANGES and meta["training_seed"]==0,"Incompatible frozen protocol")
    for name in ("test_triplets.csv","identities.csv","neighbours.npz","eligible_pairs.csv","augmentation_parameters.json"):
        ensure(sha(folder/name)==meta["files"][name],f"Frozen file changed: {name}")
    design = read_csv(folder/"identities.csv")
    views = read(folder/"augmentation_parameters.json")["views"]
    ensure(len(design)==len(views)==len(ids),"Identity count changed")
    seen = {digest(x) for x in px}
    pos = []
    for i,(r,v) in enumerate(zip(design,views)):
        ensure(int(r["index"])==v["index"]==i and ids[i]==r["identity_id"]==v["identity"],"Identity order changed")
        ensure(r["input_hash"]==digest(px[i]) and r["path"]==paths[i].relative_to(root).as_posix(),f"Gallery changed at {ids[i]}")
        ensure(r["shape"]==shapes[i] and r["base_id"]==bases[i],"Group mismatch")
        ensure(v["path"]==r["positive"]==f"positives/{i:04d}.png","Positive path mismatch")
        x = decode(folder/v["path"],128)
        h = digest(x)
        ensure(h==v["input_hash"] and h not in seen,f"Changed or duplicate positive {ids[i]}")
        seen.add(h)
        pos.append(x)
    rows = read_csv(folder/"test_triplets.csv")
    hard = {(i,j) for i,g in enumerate(bases) for j,h in enumerate(bases) if i!=j and g==h}
    expected = min(LIMIT,max(TARGET,len(hard)+2*len(ids)))
    ensure(len(rows)==meta["triplets"]==expected and len(rows)%2==0,"Wrong frozen triplet count")
    chosen = set()
    for i,r in enumerate(rows):
        a,b = int(r["anchor_index"]),int(r["negative_index"])
        ensure(0<=a<N and 0<=b<N and a!=b and (a,b) not in chosen,"Repeated or invalid directed pair")
        chosen.add((a,b))
        ensure(int(r["triplet_id"])==i and int(r["pair_id"])==i//2 and int(r["reverse_id"])==(i^1),"Incorrect triplet order")
        rev = rows[i^1]
        ensure(int(rev["anchor_index"])==b and int(rev["negative_index"])==a,"Missing reverse")
        ensure(r["anchor_id"]==r["positive_id"]==ids[a] and r["negative_id"]==ids[b],"Incorrect triplet labels")
        ensure(r["shape"]==shapes[a]==shapes[b] and r["anchor_group"]==bases[a] and r["negative_group"]==bases[b],"Invalid outline or group")
        ensure(r["difficulty"]==("hard" if (a,b) in hard else "moderate"),"Incorrect stratum")
        ensure(r["positive"]==design[a]["positive"] and r["anchor"]==design[a]["path"] and r["negative"]==design[b]["path"],"Incorrect path")
    ensure(hard<=chosen and len({a for a,b in chosen})==N,"Incomplete same-base coverage")
    ensure(Counter(r["difficulty"] for r in rows)==meta["counts"],"Inconsistent counts")
    return meta,rows,np.stack(pos)


def frozen(args):
    gallery = args.root/"test_stamp"/"gallery"
    paths = sorted(images(gallery),key=lambda x:natural(x.stem))
    ids = [p.stem for p in paths]
    ensure(len(set(map(natural,ids)))==len(paths)==N,f"Expected {N} unique numeric designs with optional underscore suffixes")
    bases = [str(natural(key)[0]) for key in ids]
    shapes = [shape_for(g) for g in bases]
    with ThreadPoolExecutor(args.workers) as pool:
        px = np.stack(list(pool.map(lambda p:decode(p,128),paths)))
    ensure(len({digest(x) for x in px})==N,"Gallery contains identical model inputs")
    folder = args.output/"fixed"
    if not folder.exists():
        stage = Path(tempfile.mkdtemp(prefix="building_",dir=args.output))
        try:
            create(stage,paths,gallery,ids,bases,shapes,px)
            validate(stage,gallery,paths,ids,bases,shapes,px)
            stage.rename(folder)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    meta,rows,positive = validate(folder,gallery,paths,ids,bases,shapes,px)
    print("Frozen evaluation",len(rows),meta["counts"],meta["shapes"],flush=True)
    return folder,meta,rows,ids,bases,shapes,px,positive


def scores(p,n,a):
    counts = np.bincount(a,minlength=N)
    win = p>n
    return dict(triplets=len(a),identities=int(np.count_nonzero(counts)),wins=int(win.sum()),
                recall1=float(win.mean()),identity_recall1=float(np.average(win,weights=1/counts[a])),
                mean_positive=float(p.mean()),mean_negative=float(n.mean()),**pair_metrics(p,n))


def evaluate(net,mode,device,batch,dest,rows,ids,bases,shapes,px,pos):
    dest.mkdir(parents=True,exist_ok=True)
    z = embed(net,px,device,batch).cpu().numpy()
    v = embed(net,pos,device,batch).cpu().numpy()
    archive(dest/"embeddings.npz",gallery=z,positives=v,identity_ids=np.asarray(ids))
    a = np.array([int(r["anchor_index"]) for r in rows])
    b = np.array([int(r["negative_index"]) for r in rows])
    hard = np.array([r["difficulty"]=="hard" for r in rows])
    shape = np.array(shapes)[a]
    groups = np.array(bases)
    t = np.arange(len(a))
    p = np.sum(z.astype(float)*v,axis=1)[a]
    n = np.sum(z[a].astype(float)*z[b],axis=1)
    margin = p-n
    active = margin<.3
    ensure(np.isfinite(margin).all() and np.allclose(n[::2],n[1::2]),"Invalid similarities")
    names = np.array(["recall1"])
    archive(dest/"triplet_scores.npz",triplet_id=t,query_index=t,pair_id=t//2,reverse_id=t^1,labels=a,
            negative_labels=b,identity_ids=np.asarray(ids),base_ids=groups,identity_shapes=np.asarray(shapes),
            hard=hard,difficulty=np.where(hard,"hard","moderate"),anchor_shape=shape,
            positive_score=p,negative_score=n,margin=margin,metrics=(margin>0).astype(float)[:,None],
            metric_names=names,ties=margin==0,active=active,loss=np.maximum(.3-margin,0))
    save(dest/"triplet_scores.csv",[dict(triplet_id=int(i),pair_id=int(i//2),anchor_id=ids[a[i]],negative_id=ids[b[i]],
        difficulty=rows[i]["difficulty"],positive_score=p[i],negative_score=n[i],margin=margin[i],correct=int(margin[i]>0),
        tie=int(margin[i]==0),active=int(active[i])) for i in t])
    summary,byid = [],[]
    for stratum,mask in (("combined",np.ones(len(a),bool)),("hard",hard),("moderate",~hard)):
        if not mask.any():
            continue
        for name in ("all",*SHAPES):
            sel = mask if name=="all" else mask & (shape==name)
            if sel.any():
                summary.append(dict(dataset="stamp",seed=TRAIN,mode=mode,stratum=stratum,shape=name,
                                    **scores(p[sel],n[sel],a[sel])))
        for j in np.unique(a[mask]):
            sel = mask & (a==j)
            byid.append(dict(mode=mode,stratum=stratum,index=int(j),identity_id=ids[j],base_id=bases[j],
                shape=shapes[j],triplets=int(sel.sum()),wins=int((margin[sel]>0).sum()),
                recall1=float((margin[sel]>0).mean()),mean_margin=float(margin[sel].mean())))
    save(dest/"identity_metrics.csv",byid)
    save(dest/"metrics.csv",summary)
    return summary


@torch.inference_mode()
def main(argv, training_seed):
    global TRAIN
    TRAIN=training_seed
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("Dataset"))
    parser.add_argument("--models",type=Path,default=Path("experiment/models"))
    parser.add_argument("--development",type=Path)
    parser.add_argument("--output",type=Path,default=Path("experiment/fixed"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--batch",type=int,default=128)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--generate-only",action="store_true")
    action.add_argument("--preflight",action="store_true")
    args = parser.parse_args(argv)
    ensure(args.batch>0 and args.workers>0,"Batch and worker count must be positive")
    ensure(not any(args.output.resolve().is_relative_to(f.resolve()) for f in (args.root,args.models)), "Use a separate output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    folder,meta,rows,ids,bases,shapes,px,pos = frozen(args)
    ensure(len(rows)==13386 and meta["counts"]=={"hard":12132,"moderate":1254},"Unexpected Evaluation Stamp schedule")
    if args.generate_only:
        print(folder.resolve())
        return
    device = torch.device(args.device)
    base = args.models/f"seed_{TRAIN}"
    dest = args.output/("preflight" if args.preflight else f"seed_{TRAIN}")
    dest.mkdir(exist_ok=True)
    save(dest/"status.json",dict(complete=False))
    report = dest/"summary.txt"
    report.write_text("Evaluation incomplete",encoding="utf-8")
    cfg,hashes,_ = verify(base,"stamp")
    known,_ = stamp_development(args)
    overlap = [(i,kind) for kind,array in (("reference",px),("positive",pos)) for i,x in enumerate(array) if digest(x) in known]
    ensure(not overlap,f"Identical development and test inputs {overlap[:10]}")
    protocol = dict(training=cfg,seed=TRAIN,epoch=EPOCHS,configurations=list(MODES),checkpoints_sha256=hashes,
        manifest_sha256=meta["manifest_sha256"],protocol_sha256=sha(folder/"test_protocol.json"),script_sha256=sha(Path(__import__("sys").argv[0])),
        device=str(device),batch=args.batch,torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        pillow=pillow_version,numpy=np.__version__,python=platform.python_version(),identical_development_inputs=0,
        metric_units="fractions",recall1="strict positive cosine > negative cosine, ties fail",
        pooled_ap="One positive and one negative per directed triplet, grouped score ties",
        eer="Linear interpolation of false acceptance and rejection rates",
        identity_recall1="Unweighted mean of within-anchor success rates for represented designs",
        active="cosine margin below 0.30",inference="Pair by triplet_id across modes. Preserve repeated positives and reverse pairs. Cluster by base group and account for shared endpoints. Seed specified by this run.",
        scope="Supplementary synthetic two-candidate evaluation. Structural difficulty groups.")
    save(dest/"protocol.json",protocol)
    lines = [f"Stamp fixed synthetic triplets | seed {TRAIN} | epoch {EPOCHS} | {N} identities | {len(set(bases))} groups",
             f"Eligible {meta['eligible_directions']} | Selected {meta['counts']}",
             "Mode Stratum N IDs R1% IdentityR1% PooledAP% EER% MeanMargin Ties"]
    if not args.preflight:
        summary = []
        for mode in MODES:
            print("Evaluating",mode,flush=True)
            ensure(sha(base/"stamp"/mode/"last.pt")==hashes[mode],"Checkpoint changed")
            net,_ = checkpoint(base,"stamp",mode,cfg)
            result = evaluate(net.to(device),mode,device,args.batch,dest/mode,rows,ids,bases,shapes,px,pos)
            del net
            summary.extend(result)
            with np.load(dest/mode/"triplet_scores.npz",allow_pickle=False) as z:
                key = digest(*(z[k] for k in ("labels","negative_labels","triplet_id","hard","pair_id","identity_ids")))
                if mode==MODES[0]:
                    ref = key
                ensure(key==ref,"Unpaired observations")
            for r in result:
                if r["shape"]=="all":
                    values = " ".join(f"{100*r[k]:.4f}" for k in ("recall1","identity_recall1","pooled_ap","eer"))
                    lines.append(f"{mode} {r['stratum']} {r['triplets']} {r['identities']} {values} {r['mean_margin']:.6f} {r['ties']}")
        save(dest/"metrics.csv",summary)
        all_rows = {(r["mode"],r["stratum"],r["shape"]):r for r in summary}
        comparisons = []
        for r in summary:
            for other in MODES:
                if MODES.index(other)<=MODES.index(r["mode"]):
                    continue
                b = all_rows[other,r["stratum"],r["shape"]]
                comparisons.append(dict(first=r["mode"],second=other,stratum=r["stratum"],shape=r["shape"],
                    **{k+"_delta_pp":100*(r[k]-b[k]) for k in ("recall1","identity_recall1","pooled_ap","eer")}))
        save(dest/"paired_differences.csv",comparisons)
    else:
        lines.append("Preflight passed. No evaluation performed.")
    report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    save(dest/"status.json",dict(complete=True,preflight=args.preflight,triplets=len(rows),manifest_sha256=meta["manifest_sha256"],
         evaluated_modes=[] if args.preflight else list(MODES),seconds=time.perf_counter()-start))
    print(report.read_text(encoding="utf-8"))
    print(report.resolve())
