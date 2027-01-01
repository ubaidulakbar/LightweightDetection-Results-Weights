import argparse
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
from PIL import Image, ImageOps, ImageDraw, __version__ as pillow_version

EPOCHS = 80
from allocate_negatives import MODES
METRICS = ("recall1","recall5","recall10","map","map_at_r")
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


STAMP_N, CASES, SOP_N, SOP_IMAGES = 627, 6066, 11316, 60502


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


def native_hash(path):
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB",rgba.size,"white")
            im.paste(rgba,mask=rgba.getchannel("A"))
        else:
            im = im.convert("RGB")
        return digest(np.asarray(im.size,dtype=np.int64),np.asarray(im))


def stamp_cases(root, gallery, ids, pixels, out, workers, side, query_role):
    folders = root/"triplets"
    grouped = defaultdict(list)
    for p in images(folders):
        grouped[p.parent].append(p)
    ensure(len(grouped) == CASES, f"Expected {CASES} triplet folders, found {len(grouped)}")
    overrides = {}
    if (root/"triplets.csv").exists():
        for row in read_csv(root/"triplets.csv"):
            key = row["folder"].replace(chr(92),"/")
            ensure(key not in overrides, f"Duplicate manifest row {key}")
            overrides[key] = row
    by_name = {s.casefold():i for i,s in enumerate(ids)}
    by_hash = {digest(x):i for i,x in enumerate(pixels)}
    ensure(len(by_name) == len(by_hash) == len(ids), "Duplicate gallery names or identical model inputs")
    roles = ({"a","anchor","anc","query","q"}, {"p","pos","positive","match"}, {"n","neg","negative","impostor"})
    def role(p):
        parts = set(re.findall("[a-z]+", p.stem.lower()))
        found = [i for i,r in enumerate(roles) if parts & r]
        return found[0] if len(found)==1 else -1
    def resolve(entry):
        directory, files = entry
        key = directory.relative_to(folders).as_posix()
        blank = dict(folder=key, anchor="", positive="", negative="", identity="", negative_identity="", full_query="", files=" | ".join(p.name for p in files))
        try:
            ensure(len(files)==3, "Expected three images")
            row = overrides.get(key,{})
            tokens = [v.strip() for v in directory.name.split("--")]
            ensure(len(tokens)==2 and all(tokens), "Expected two gallery IDs separated by --")
            if side=="right":
                tokens.reverse()
            expected = {}
            for column,token in zip(("identity","negative_identity"),tokens):
                ensure(token.casefold() in by_name, f"Gallery ID {token} missing")
                expected[column] = by_name[token.casefold()]
                blank[column] = ids[expected[column]]
                explicit = row.get(column,"").strip()
                ensure(not explicit or explicit.casefold()==token.casefold(), f"Manifest and folder disagree on {column}")
            if row:
                paths = [directory/row[x] for x in ("anchor","positive","negative")]
                ensure(set(paths)==set(files), "Manifest filenames do not match")
            else:
                ensure(sorted(map(role, files)) == [0,1,2], "Ambiguous roles")
                paths = sorted(files,key=role)
            blank.update(anchor=paths[0].name, positive=paths[1].name, negative=paths[2].name)
            arr = [decode(p,128) for p in paths]
            hashes = [digest(x) for x in arr]
            matches = [by_hash.get(h) for h in hashes]
            y, ny = expected["identity"], expected["negative_identity"]
            for role_name, match, target in zip(("anchor","positive","negative"),matches,(y,y,ny)):
                blank[role_name+"_gallery_match"] = "" if match is None else ids[match]
                if match is not None and match != target: raise ValueError(f"{role_name} exactly matches {ids[match]} instead of {ids[target]}")
            ensure(y != ny, "Negative has same identity")
            blank.update(identity=ids[y],negative_identity=ids[ny])
            same = [(i,j,k) for i,j,k in ((0,1,"A=P"),(0,2,"A=N"),(1,2,"P=N")) if hashes[i]==hashes[j]]
            blank.update(duplicate_input="|".join(k for i,j,k in same),duplicate_native="",duplicate_bytes="")
            if same:
                native = [native_hash(p) for p in paths]
                raw = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
                blank["duplicate_native"] = "|".join(k for i,j,k in same if native[i]==native[j])
                blank["duplicate_bytes"] = "|".join(k for i,j,k in same if raw[i]==raw[j])
            query = row.get("full_query","").strip().lower() or query_role
            if query == "auto":
                query = "anchor" if matches[1] is not None else "positive"
            ensure(query in ("anchor","positive"), "Invalid full_query")
            qi = int(query=="positive")
            blank["query_is_gallery"] = int(matches[qi] is not None)
            blank["full_query"] = query
            return blank, arr, hashes, y, ny, qi
        except (ValueError,KeyError,OSError) as exc:
            blank["error"] = str(exc)
            return blank, None
    rows, failed, unique, qmap, pairs, labels, paths = [], [], {}, {}, [], [], []
    extra = []
    targets = defaultdict(set)
    for i,x in enumerate(pixels):
        unique[digest(x)] = (i,i)
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(resolve, sorted(grouped.items())):
            r = result[0]
            if result[1] is None:
                failed.append(r)
                continue
            _, arr, hashes, y, ny, qi = result
            indices = []
            for j,(x,h) in enumerate(zip(arr,hashes)):
                target = ny if j==2 else y
                if h not in unique:
                    unique[h] = (len(gallery)+len(extra),target)
                    extra.append(x)
                idx = unique[h][0]
                targets[idx].add(target)
                indices.append(idx)
                r[("anchor","positive","negative")[j]+"_hash"] = h
            pairs.append(indices)
            rows.append(dict(**r,query_index=-1,label=y,negative_label=ny,case_index=len(rows)))
    if failed:
        save(out/"unresolved.csv",failed)
        reasons = Counter(r["error"] for r in failed)
        raise ValueError(f"{len(failed)} unresolved cases. First errors {reasons.most_common(3)}. See {out/'unresolved.csv'}")
    (out/"unresolved.csv").unlink(missing_ok=True)
    ensure(len(rows)==CASES, "Incomplete cases")
    ensure(set(overrides) <= {r["folder"] for r in rows}, "Unknown triplet folder in manifest")
    conflicts = {i for i,v in targets.items() if len(v)>1}
    flagged = []
    for r,indices in zip(rows,pairs):
        idx = indices[int(r["full_query"]=="positive")]
        r["label_conflict_roles"] = "|".join(role for role,i in zip(("anchor","positive","negative"),indices) if i in conflicts)
        r["distinct_case"] = int(not r["duplicate_input"] and not r["label_conflict_roles"])
        r["query_exclusion"] = "gallery_copy" if r["query_is_gallery"] else "conflicting_labels" if idx in conflicts else ""
        if not r["distinct_case"] or r["query_exclusion"]:
            flagged.append(r)
        if r["query_exclusion"]:
            continue
        if idx not in qmap:
            qmap[idx] = len(qmap)
            labels.append(r["label"])
            paths.append(r["folder"]+"/"+r[r["full_query"]])
        r["query_index"] = qmap[idx]
    save(out/"cases.csv",rows)
    if flagged:
        save(out/"flagged_cases.csv",flagged)
    else:
        (out/"flagged_cases.csv").unlink(missing_ok=True)
    duplicates = [r for r in rows if r["duplicate_input"]]
    stats = dict(total_cases=len(rows),duplicate_cases=len(duplicates),
        duplicate_combinations=dict(Counter(r["duplicate_input"] for r in duplicates)),
        same_native_pixels=sum(bool(r["duplicate_native"]) for r in duplicates),
        same_file_bytes=sum(bool(r["duplicate_bytes"]) for r in duplicates),
        resize_only=sum(not r["duplicate_native"] for r in duplicates),
        conflicting_inputs=len(conflicts),cases_with_conflicts=sum(bool(r["label_conflict_roles"]) for r in rows),
        distinct_cases=sum(r["distinct_case"] for r in rows),
        query_exclusions=dict(Counter(r["query_exclusion"] for r in rows if r["query_exclusion"])),
        unique_queries=len(qmap),query_identities=len(set(labels)))
    save(out/"duplicate_audit.json",stats)
    print("Stamp case audit",stats,flush=True)
    ensure(len(qmap)>0 and stats["distinct_cases"]>0,"No valid queries or distinct cases. Check folder interpretation.")
    sample = list(np.linspace(0,len(rows)-1,min(10,len(rows)),dtype=int))
    if flagged:
        sample += [flagged[j]["case_index"] for j in np.linspace(0,len(flagged)-1,min(6,len(flagged)),dtype=int)]
    page = Image.new("RGB",(800,35+len(sample)*163),"white")
    draw = ImageDraw.Draw(page)
    for j,name in enumerate(("Gallery A/P","Anchor","Positive","Negative","Gallery N")):
        draw.text((j*160+7,10),name,fill="black")
    for i,k in enumerate(sample):
        row = rows[k]
        ty = 35+i*163
        draw.text((7,ty),row["folder"]+"  Query = "+row["full_query"]+"  "+row["duplicate_input"]+" "+row["query_exclusion"],fill="black")
        for col,idx in enumerate((row["label"],*pairs[k],row["negative_label"])):
            arr = pixels[idx] if idx<len(ids) else extra[idx-len(ids)]
            page.paste(Image.fromarray(arr),(col*160+10,ty+22))
    page.save(out/"mapping_review.png")
    return np.stack(extra), np.array(list(qmap)), np.array(labels), paths, np.array(pairs), rows


def cache(paths, workers):
    array = np.empty((len(paths),128,128,3),dtype=np.uint8)
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0,len(paths),512):
            for j,x in enumerate(pool.map(lambda p: decode(p,128),paths[start:start+512])):
                array[start+j] = x
    return array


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


def check_stamp_inputs(args, gallery, cases, out):
    known,root = stamp_development(args)
    matches = []
    def check_input(path,role,h):
        for key,split in known.get(h,()):
            matches.append(dict(test_file=path,role=role,development_id=key,split=split,input_hash=h))
    for r in gallery:
        check_input(r["path"],"gallery",r["input_hash"])
    for r in cases:
        for role in ("anchor","positive","negative"):
            check_input("triplets/"+r["folder"]+"/"+r[role],role,r[role+"_hash"])
    target = out/"identical_inputs.csv"
    if matches:
        save(target,matches)
        raise ValueError(f"Found identical development and test inputs. Review {target}")
    if target.exists():
        target.unlink()
    return str(root)


def prepare(d, root, dev_ids, out, args, device):
    stamp = d=="stamp"
    root = root/("test_stamp" if stamp else "test_SOP")
    folder = root/"gallery" if stamp else root
    paths = images(folder)
    keys = [p.stem if stamp else p.parent.relative_to(root).as_posix() for p in paths]
    ids = list(dict.fromkeys(keys))
    ensure(len(ids)==(STAMP_N if stamp else SOP_N) and len(paths)==(STAMP_N if stamp else SOP_IMAGES),
           f"{d} found {len(ids)} identities and {len(paths)} images. Check folder layout.")
    shared = sorted(set(ids).intersection(dev_ids))
    if not stamp:
        ensure(not shared, f"{d} development/test identity overlap")
    counts = Counter(keys)
    sizes = np.array([counts[x] for x in ids],np.int64)
    ensure(stamp or sizes.min()>=2, "SOP identity lacks another view")
    gy = np.repeat(np.arange(len(ids)),sizes)
    ensure(all(keys[i]==ids[j] for i,j in enumerate(gy)), "Noncontiguous identity images")
    px = cache(paths,args.workers)
    hashes = [digest(x) for x in px]
    gallery = [dict(index=i,path=p.relative_to(root).as_posix(),label=int(gy[i]),identity=keys[i],input_hash=hashes[i]) for i,p in enumerate(paths)]
    save(out/"gallery.csv",gallery)
    data = dict(px=px,gy=gy,sizes=sizes,ids=ids)
    if stamp:
        extra, qi, y, qpaths, pairs, cases = stamp_cases(root,paths,ids,px,out,args.workers,args.anchor_side,args.stamp_query)
        check_stamp_inputs(args,gallery,cases,out)
        data.update(extra=extra,qi=qi,y=y,pairs=pairs,cases=cases)
        queries = [dict(index=i,path="triplets/"+qpaths[i],label=int(j),identity=ids[j],input_hash=digest(extra[qi[i]-len(ids)])) for i,j in enumerate(y)]
        rng = np.random.default_rng(19871)
        params = rng.random((5,len(ids),6),dtype=np.float32)
        data["params"] = params
        archive(out/"view_parameters.npz",params=params,labels=np.tile(gy,5))
    else:
        queries = gallery
        data["y"] = gy
    save(out/"queries.csv",queries)
    nb, _, features = graph(torch.from_numpy(px),sizes,device)
    k = max(1,round(.05*(len(ids)-1)))
    nb = nb[:,:k]
    density = np.concatenate([np.einsum("ij,ikj->i",features[i:i+64],features[nb[i:i+64]])/k for i in range(0,len(ids),64)])
    bins = np.argsort(np.argsort(density,kind="stable"),kind="stable")*3//len(ids)
    nq = np.bincount(data["y"],minlength=len(ids))
    save(out/"identities.csv",[dict(index=i,identity_id=x,category="" if stamp else x.split("/")[0],images=int(sizes[i]),
        queries=int(nq[i]),density=float(density[i]),density_group=("low","medium","high")[bins[i]]) for i,x in enumerate(ids)])
    archive(out/"neighbours.npz",indices=nb,density=density,density_group=bins)
    data["nb"] = nb
    audit = dict(gallery=len(paths),identities=len(ids),queries=len(queries),query_identities=int((nq>0).sum()),
                 duplicate_gallery_inputs=len(paths)-len(set(hashes)),neighbours=k,identity_overlap="split_local_ids" if stamp else 0,
                 gallery_sha256=digest(np.array(hashes)),queries_sha256=digest(np.array([r["input_hash"] for r in queries])))
    if stamp:
        audit.update(case_audit=read(out/"duplicate_audit.json"),anchor_side=args.anchor_side,exact_gallery_matches={k:sum(bool(r[k+"_gallery_match"]) for r in cases) for k in ("anchor","positive","negative")},shared_filename_stems=len(shared),identical_development_inputs=0,development_fingerprint_verified=True,cases=len(cases),repeated_queries=sum(r["query_index"]>=0 for r in cases)-len(queries),full_query_roles=dict(Counter(r["full_query"] for r in cases)))
    save(out/"audit.json",audit)
    return data,audit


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


def compute_ranks(q,g,y,gy,nb,loo,block):
    device = g.device
    labels = torch.as_tensor(y,device=device)
    gallery = torch.as_tensor(gy,device=device)
    sets = {"full":[]}
    if nb is not None:
        allowed = torch.eye(len(nb),device=device,dtype=torch.bool)
        allowed.scatter_(1,torch.as_tensor(nb,dtype=torch.long,device=device),True)
        sets["similar"] = []
    for start in range(0,len(q),block):
        sim = q[start:start+block] @ g.T
        label = labels[start:start+len(sim)]
        ix = torch.arange(len(sim),device=device)
        if loo:
            sim[ix,ix+start] = -torch.inf
        for panel,records in sets.items():
            scores = sim if panel=="full" else sim.masked_fill(~allowed[label][:,gallery],-torch.inf)
            order = scores.argsort(dim=1,descending=True,stable=True)
            keep = scores.isfinite()
            hits = (gallery[order]==label[:,None]) & keep.gather(1,order)
            n = hits.sum(1)
            ensure((n>0).all(), "Missing relevant gallery image")
            rank = torch.arange(1,g.size(0)+1,device=device)[None,:]
            precision = hits.cumsum(1,dtype=torch.int32)/rank
            ap = (precision*hits).sum(1)/n
            apr = (precision*hits*(rank<=n[:,None])).sum(1)/n
            first = hits.int().argmax(1)+1
            pos = scores.masked_fill(gallery[None,:]!=label[:,None],-torch.inf).amax(1)
            neg = scores.masked_fill(gallery[None,:]==label[:,None],-torch.inf).amax(1)
            top = order[:,:10]
            top_scores = scores.gather(1,top)
            top = top.masked_fill(~top_scores.isfinite(),-1)
            m = torch.stack([*(first<=k for k in (1,5,10)),ap,apr],1)
            records.append(dict(metrics=m.cpu().numpy(),labels=label.cpu().numpy(),first_rank=first.cpu().numpy(),
                relevant=n.cpu().numpy(),gallery_count=keep.sum(1).cpu().numpy(),best_positive=pos.cpu().numpy(),
                best_negative=neg.cpu().numpy(),top_indices=top.int().cpu().numpy(),top_scores=top_scores.cpu().numpy()))
    return {panel:{k:np.concatenate([r[k] for r in records]) for k in records[0]} for panel,records in sets.items()}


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


def evaluate(net,data,d,mode,out,args,device):
    stamp = d=="stamp"
    g = embed(net,data["px"],device,args.batch)
    gy,y = data["gy"],data["y"]
    reports = []
    def record(name, result, extra=None):
        m = result["metrics"]
        labels = result["labels"]
        ensure(np.isfinite(m).all() and ((m>=0)&(m<=1)).all(),"Invalid retrieval metrics")
        counts = np.bincount(labels)
        row = dict(dataset=d,seed=TRAIN,mode=mode,protocol=name,queries=len(labels),identities=int((counts>0).sum()))
        for j,k in enumerate(METRICS[:m.shape[1]]):
            row[k] = float(m[:,j].mean(dtype=float))
            row["identity_"+k] = float(np.average(m[:,j],weights=1/counts[labels]))
        if extra:
            row.update(extra)
        archive(out/(name+".npz"),metric_names=np.array(METRICS[:m.shape[1]]),query_index=np.arange(len(labels)),**result)
        reports.append(row)
        print(d,mode,name,"R@1",round(row["recall1"]*100,3),flush=True)
    if stamp:
        all_z = torch.cat([g,embed(net,data["extra"],device,args.batch)])
        q = all_z[torch.as_tensor(data["qi"],device=device)]
        a,p,n = all_z[torch.as_tensor(data["pairs"],device=device)].unbind(1)
        ps,ns = [(a*x).sum(1).cpu().numpy() for x in (p,n)]
        labels = np.array([r["label"] for r in data["cases"]])
        negatives = np.array([r["negative_label"] for r in data["cases"]])
        distinct = np.array([bool(r["distinct_case"]) for r in data["cases"]])
        fq = np.array([r["query_index"] for r in data["cases"]])
        for panel,sel in (("two_candidate",np.ones(len(ps),bool)),("two_candidate_distinct",distinct)):
            record(panel,dict(metrics=(ps[sel]>ns[sel]).astype(float)[:,None],labels=labels[sel],negative_labels=negatives[sel],
                positive_score=ps[sel],negative_score=ns[sel],margin=(ps-ns)[sel],full_query_index=fq[sel],
                case_index=np.flatnonzero(sel),distinct_case=distinct[sel]),pair_metrics(ps[sel],ns[sel]))
    else:
        q = g
    vectors = dict(gallery=g.cpu().numpy(),gallery_labels=gy,query_labels=y)
    if stamp:
        vectors["queries"] = q.cpu().numpy()
    archive(out/"embeddings.npz",**vectors)
    for panel,result in compute_ranks(q,g,y,gy,data["nb"],not stamp,args.block).items():
        record(panel,result)
    if stamp:
        for panel,strength in (("mild",.5),("moderate",1.),("severe",1.5)):
            views = torch.cat([embed(net,data["px"],device,args.batch,v,strength) for v in data["params"]])
            result = compute_ranks(views,g,np.tile(gy,5),gy,None,False,args.block)["full"]
            result["view_index"] = np.repeat(np.arange(5),len(gy))
            record(panel,result)
    save(out/"metrics.csv",reports)
    return reports


@torch.inference_mode()
def main(argv, training_seed):
    global TRAIN
    TRAIN=training_seed
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("Dataset"))
    parser.add_argument("--development",type=Path)
    parser.add_argument("--models",type=Path,default=Path("experiment/models"))
    parser.add_argument("--output",type=Path,default=Path("experiment/gallery"))
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--block",type=int,default=128)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--anchor-side",choices=("left","right"),default="left")
    parser.add_argument("--stamp-query",choices=("auto","anchor","positive"),default="auto")
    parser.add_argument("--preflight",action="store_true")
    args = parser.parse_args(argv)
    ensure(min(args.batch,args.block,args.workers)>0,"Invalid batch, block or worker count")
    device = torch.device(args.device)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = args.models/f"seed_{TRAIN}"
    root = args.output/("preflight" if args.preflight else f"seed_{TRAIN}")
    ensure(not any(root.resolve().is_relative_to(p.resolve()) for p in (args.root,args.models)), "Use a separate output folder")
    root.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    report = root/"summary.txt"
    report.write_text("Incomplete evaluation. Check status.json.",encoding="utf-8")
    save(root/"status.json",dict(complete=False))
    try:
        checked = {d:verify(base,d) for d in ("stamp","sop")}
        protocol = dict(seed=TRAIN,epoch=EPOCHS,configs=list(MODES),models={d:obj[0] for d,obj in checked.items()},
            checkpoints_sha256={d:obj[1] for d,obj in checked.items()},script_sha256=hashlib.sha256(Path(__import__("sys").argv[0]).read_bytes()).hexdigest(),
            python=platform.python_version(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),numpy=np.__version__,
            pillow=pillow_version,device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
            batch=args.batch,block=args.block,metric_units="fraction",distance="unit embedding cosine",tie_rule="stable gallery order",
            anchor_side=args.anchor_side,stamp_query=args.stamp_query,
            stamp_ids="Separate development and test numbering. Exact RGB inputs checked across splits. Design separation supplied by dataset owner.",
            full="Stamp unique 128x128 RGB query inputs vs original gallery. SOP every image vs all others.",
            similar="All positives and images of nearest 5 percent of other identities by training descriptor. SOP identity descriptors include query views.",
            two_candidate="All original anchor-positive-negative cases. Strict positive cosine greater than negative. Ties count as failures. Pooled AP groups ties. EER interpolated.",
            two_candidate_distinct="Sensitivity analysis. Three different RGB inputs at 128x128 and no conflicting labels. Retain original case_index.",
            query_policy="Exclude exact gallery copies and queries with conflicting identity labels. Deduplicate other queries independently of the two-candidate filter. A full_query_index of -1 marks an excluded query.",
            synthetic="Five fixed views per gallery reference using training parameters with seed 19871, strengths 0.5, 1, 1.5 and severe blur.",
            inference="Use identical query_index and labels across modes within each panel. Resample identities jointly. Single seed, fixed gallery. SOP queries use gallery embeddings.")
        save(root/"protocol.json",protocol)
        summaries = []
        lines = [f"Evaluation | seed {TRAIN} | fixed final checkpoint | percentages","Dataset Mode Protocol Queries IDs R1 R5 R10 mAP mAP@R IdentityR1 PooledAP EER"]
        for d,(cfg,hashes,dev_ids) in checked.items():
            out = root/d
            out.mkdir(exist_ok=True)
            print("Preparing",d,flush=True)
            data,audit = prepare(d,args.root,dev_ids,out,args,device)
            print(audit,flush=True)
            lines.append(d+" "+json.dumps(audit))
            if not args.preflight:
                for mode in MODES:
                    run = out/mode
                    run.mkdir(exist_ok=True)
                    net,_ = checkpoint(base,d,mode,cfg)
                    net.to(device)
                    records = evaluate(net,data,d,mode,run,args,device)
                    del net
                    for r in records:
                        summaries.append(r)
                        fields = [d,mode,r["protocol"],str(r["queries"]),str(r["identities"])]
                        fields.extend(f"{100*r[k]:.3f}" if k in r else "-" for k in (*METRICS,"identity_recall1","pooled_ap","eer"))
                        lines.append(" ".join(fields))
                    save(root/"metrics.csv",summaries)
            del data
        if not args.preflight:
            ensure(len(summaries)==9*len(MODES),"Incomplete test panels")
            for d in checked:
                for panel in {r["protocol"] for r in summaries if r["dataset"]==d}:
                    for mode in MODES:
                        with np.load(root/d/mode/(panel+".npz"),allow_pickle=False) as z:
                            key = digest(z["labels"],z["query_index"],z["case_index"] if "case_index" in z else z["query_index"])
                            if mode==MODES[0]:
                                ref = key
                            ensure(ref==key,"Unpaired test queries")
        else:
            lines.append("Preflight only. No test scores computed.")
        report.write_text("\n".join(lines)+"\n",encoding="utf-8")
        save(root/"status.json",dict(complete=True,preflight=args.preflight,rows=len(summaries),seconds=time.perf_counter()-start))
        print(report.resolve())
    except Exception as exc:
        save(root/"status.json",dict(complete=False,error=str(exc)))
        report.write_text("Incomplete evaluation. "+str(exc),encoding="utf-8")
        raise
