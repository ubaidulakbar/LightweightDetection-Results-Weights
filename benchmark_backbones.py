import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision import models

NETWORKS = {
    "mobilenet_v3_small": models.mobilenet_v3_small,
    "shufflenet_v2_x0_5": models.shufflenet_v2_x0_5,
    "efficientnet_b0": models.efficientnet_b0
}
ROOTS = {"stamp": "train_stamp", "sop": "train_SOP"}
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
MB = 1024 ** 2
FIELDS = ("model", "batch", "precision", "source", "augmentation")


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


def inventory(args, name):
    base = Path(args.root) / ROOTS[name]
    if name == "stamp" and not base.is_dir():
        base = Path(args.root) / "Training"
    manifest = Path(args.splits) / name / "identities.csv"
    ensure(base.is_dir(), f"Missing training directory {base}")
    ensure(manifest.is_file(), f"Missing training split {manifest}")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda x: int(x["identity_index"]))
    ids = [r["identity_id"].replace(chr(92), "/") for r in rows]
    ensure(len(set(ids)) == len(ids) and len(ids) >= 9, "Invalid identity list")
    ensure(all(int(r["identity_index"]) == i for i,r in enumerate(rows)), "Invalid identity order")
    groups = {key: [] for key in ids}
    for path in sorted(base.rglob("*")):
        if path.suffix.lower() not in EXT or path.name.startswith(".") or not path.is_file():
            continue
        key = path.stem if name == "stamp" else path.parent.relative_to(base).as_posix()
        if key in groups:
            groups[key].append(path)
    sizes = np.array([len(groups[k]) for k in ids], dtype=np.int64)
    for i, r in enumerate(rows):
        ensure(sizes[i] == int(r["image_count"]), f"Image count mismatch for {ids[i]} in {base}")
    ensure(np.all(sizes == 1) if name == "stamp" else np.all(sizes >= 2), "Invalid training split")
    paths = [path for k in ids for path in groups[k]]
    return paths, sizes, hashlib.sha256(manifest.read_bytes()).hexdigest()


def schedule(sizes, name, seed, count):
    rng = np.random.default_rng([seed, int(name == "sop")])
    n = len(sizes)
    offsets = np.cumsum(sizes) - sizes
    result = []
    for _ in range(math.ceil(count / (8*n))):
        order = rng.permutation(n)
        shifts = rng.choice(n-1, size=8, replace=False) + 1
        a = np.repeat(order, 8)
        b = order[(np.arange(n)[:, None] + shifts) % n].reshape(-1)
        ai = rng.integers(sizes[a])
        pi = (ai + rng.integers(1, np.maximum(sizes[a], 2))) % sizes[a]
        ni = rng.integers(sizes[b])
        ensure((a != b).all() and (name == "stamp" or (ai != pi).all()), "Invalid triplets")
        triples = np.column_stack((offsets[a]+ai, offsets[a]+pi, offsets[b]+ni))
        result.append(triples[rng.permutation(len(a))])
    return np.concatenate(result)[:count], rng.random((count, 3, 6), dtype=np.float32)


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


class Workload:
    def __init__(self, args, name):
        paths, sizes, identity_hash = inventory(args, name)
        self.size = args.size
        self.stamp = name == "stamp"
        self.name = name
        self.epoch_size = 8 * len(sizes)
        triples, params = schedule(sizes, name, args.seed, args.warmup + args.samples)
        used, indices = np.unique(triples.reshape(-1), return_inverse=True)
        self.paths = [paths[int(k)] for k in used]
        self.indices = torch.from_numpy(indices.reshape(-1,3))
        self.params = torch.from_numpy(params)
        self.cache = None
        self.info = dict(dataset=name, identities=len(sizes), images=len(paths), epoch_triplets=self.epoch_size,
                         cached_images=len(used), cache_mib=len(used)*3*args.size**2/MB,
                         full_cache_mib=len(paths)*3*args.size**2/MB, split_hash=identity_hash,
                         sample_hash=hashlib.sha256(triples.tobytes()+params.tobytes()).hexdigest())

    def build(self, workers):
        t = perf_counter()
        self.cache = torch.empty((len(self.paths), self.size, self.size, 3), dtype=torch.uint8)
        array = self.cache.numpy()

        def fill(i):
            array[i] = decode(self.paths[i], self.size)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for _ in pool.map(fill, range(len(self.paths))):
                pass
        self.info["cache_build_seconds"] = round(perf_counter()-t, 3)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, task):
        start, stop, source, location = task
        ix = self.indices[start:stop].reshape(-1)
        params = self.params[start:stop].reshape(-1,6)
        if source == "ram":
            x = torch.index_select(self.cache, 0, ix)
        else:
            x = torch.from_numpy(np.stack([decode(self.paths[i], self.size) for i in ix.tolist()]))
        if location == "cpu":
            return augment(x, params, self.stamp), params
        return x, params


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


def make_model(name, dim):
    net = NETWORKS[name](weights=None)
    if name == "shufflenet_v2_x0_5":
        width = net.fc.in_features
        net.fc = nn.Identity()
    else:
        width = net.classifier[0].in_features if name == "mobilenet_v3_small" else net.classifier[-1].in_features
        net.classifier = nn.Identity()
    return nn.Sequential(net, nn.Linear(width, 512), nn.ReLU(), nn.Dropout(.15), nn.Linear(512, dim))


class Utilization:
    def __init__(self, device):
        self.values = []
        self.proc = None
        if device.type != "cuda" or not shutil.which("nvidia-smi"):
            return
        idx = device.index if device.index is not None else torch.cuda.current_device()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        gpu = visible[idx].strip() if idx < len(visible) and visible[idx].strip() else str(idx)
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "-i", gpu, "--query-gpu=utilization.gpu",
                                          "--format=csv,noheader,nounits", "-lms", "250"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            try:
                self.values.append((perf_counter(), float(line.strip())))
            except ValueError:
                continue

    def mean(self, start, stop):
        values = [v for t,v in self.values if start <= t <= stop]
        return round(statistics.mean(values),2) if values else None

    def close(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(args, device, data, loader, cfg, monitor):
    name, batch, precision, source, location = cfg
    cuda = device.type == "cuda"
    amp = precision == "amp"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    net = make_model(name, args.dim).train().to(device)
    if cuda:
        net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.)
    total = sum(p.numel() for p in net.parameters())
    first = next(net.parameters())

    def window(start, count):
        tasks = [(i, i+batch, source, location) for i in range(start, start+count, batch)]
        stats = []
        wait = 0.
        sync(device)
        begin = perf_counter()
        iterator = loader.batches(tasks)
        wait += perf_counter() - begin
        for _ in tasks:
            t = perf_counter()
            x, params = next(iterator)
            wait += perf_counter()-t
            x = x.to(device, non_blocking=cuda)
            if location == "gpu":
                x = augment(x, params.to(device,non_blocking=True), data.stamp)
            if cuda:
                x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                emb = net(x)
            a, p, n = F.normalize(emb.float(),dim=1).reshape(batch,3,-1).unbind(1)
            pos = (a*p).sum(1)
            neg = (a*n).sum(1)
            losses = F.relu(neg-pos+args.margin)
            loss = losses.mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            stats.append(torch.stack((loss.detach(),(losses.detach()>0).float().mean(),
                                      pos.detach().mean(),neg.detach().mean())))
        sync(device)
        end = perf_counter()
        stats = torch.stack(stats)
        if not bool(torch.isfinite(stats).all()):
            raise FloatingPointError("Nonfinite loss or cosine similarity")
        return begin, end, wait, stats.mean(0).tolist()

    window(0, args.warmup)
    before = int(opt.state[first].get("step",0))
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start, end, wait, stats = window(args.warmup, args.samples)
    duration = end-start
    steps = args.samples//batch
    skipped = steps-(int(opt.state[first].get("step",0))-before)
    finite = torch.stack([torch.isfinite(p.detach()).all() for p in net.parameters()]).all().item()
    if not finite:
        raise FloatingPointError("Nonfinite parameters")
    epoch = duration * data.epoch_size / args.samples
    return dict(status="ok" if skipped == 0 else "skipped_updates", parameters=total,
                measured_triplets=args.samples, measured_steps=steps, skipped_updates=skipped,
                warmup_skips=args.warmup//batch-before, seconds=round(duration,5),
                triplets_s=round(args.samples/duration,3), images_s=round(3*args.samples/duration,3),
                loader_wait_ms_step=round(1000*wait/steps,3), loader_wait_pct=round(100*wait/duration,2),
                gpu_util_pct=monitor.mean(start,end),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated(device)/MB,2) if cuda else None,
                peak_reserved_mib=round(torch.cuda.max_memory_reserved(device)/MB,2) if cuda else None,
                epoch_seconds=round(epoch,4), loss=stats[0], active=stats[1],
                positive_cosine=stats[2], negative_cosine=stats[3])


def ranking(rows, phase, names, repeats, args):
    groups = defaultdict(list)
    for r in rows:
        if r["phase"] == phase:
            groups[tuple(r[k] for k in FIELDS)].append(r)
    result = []
    for cfg, entries in groups.items():
        if len(entries) != len(names)*repeats or any(r["status"] != "ok" for r in entries):
            continue
        item = dict(zip(FIELDS,cfg))
        seconds = 0.
        for name in names:
            values = [r["epoch_seconds"] for r in entries if r["dataset"] == name]
            ensure(len(values) == repeats, "Incomplete benchmark")
            t = statistics.median(values)
            item[name+"_epoch_seconds"] = round(t,3)
            item[name+"_range_pct"] = round(100*(max(values)-min(values))/t,2) if repeats>1 else None
            seconds += t
        item["combined_epoch_seconds"] = round(seconds,4)
        item["training_hours_4_modes_3_seeds"] = round(seconds*args.epochs*12/3600,3)
        item["peak_allocated_mib"] = max((r["peak_allocated_mib"] or 0 for r in entries)) or None
        result.append(item)
    return sorted(result, key=lambda row: row["combined_epoch_seconds"])


def benchmark(args, device, data, phase, candidates, repeats, rows, output, monitor):
    workers = args.workers
    loader = BatchStream(data,workers,device)
    for rep in range(repeats):
        sequence = list(candidates)
        random.Random(args.seed + rep + 100*int(data.stamp) + 1000*int(phase=="confirm")).shuffle(sequence)
        for i, cfg in enumerate(sequence,1):
            row = dict(phase=phase,dataset=data.name,repeat=rep+1,workers=workers,**dict(zip(FIELDS,cfg)))
            print(phase,data.name,rep+1,f"{i}/{len(sequence)}",*cfg,flush=True)
            release(device)
            try:
                row.update(run(args,device,data,loader,cfg,monitor))
            except (RuntimeError, MemoryError, FloatingPointError) as exc:
                message = str(exc)
                if isinstance(exc,MemoryError) or "out of memory" in message.lower() or "can't allocate memory" in message.lower():
                    status = "oom"
                elif isinstance(exc,FloatingPointError):
                    status = "nonfinite"
                else:
                    status = "error"
                row.update(status=status,error=message[:1200])
            rows.append(row)
            save(output/"trials.csv",rows)
            print(row["status"],row.get("triplets_s",row.get("error","")),flush=True)
            release(device)
    loader.close()
    del loader
    gc.collect()


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--root",default="Dataset")
    p.add_argument("--splits",default="splits")
    p.add_argument("--output",default="benchmark")
    p.add_argument("--dataset",choices=["both",*ROOTS],default="both")
    p.add_argument("--device",default="auto")
    p.add_argument("--models",nargs="+",choices=list(NETWORKS),default=list(NETWORKS))
    p.add_argument("--batches",nargs="+",type=int,default=[64,128,256])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--size",type=int,default=128)
    p.add_argument("--dim",type=int,default=128)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--margin",type=float,default=.30)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--samples",type=int,default=2048)
    p.add_argument("--warmup",type=int,default=512)
    p.add_argument("--finalists",type=int,default=2)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--epochs",type=int,default=35)
    p.add_argument("--preflight",action="store_true")
    a = p.parse_args()
    a.models = list(dict.fromkeys(a.models))
    a.batches = sorted(set(a.batches))
    ensure(a.workers>=0 and 0<=a.seed<2**32 and a.size>=32 and a.dim>=2 and a.lr>0 and a.margin>0,
           "Invalid model or worker settings")
    ensure(min(a.threads,a.samples,a.warmup,a.repeats,a.finalists,a.epochs,*a.batches)>0,"Invalid benchmark size")
    ensure(all(a.samples%b==0 and a.warmup%b==0 for b in a.batches),
           "Warmup and measured triplet counts must be divisible by every batch size")
    return a


def main():
    args = parse()
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    ensure(device.type in ("cuda","cpu"),"Select cuda or cpu")
    cuda = device.type == "cuda"
    if cuda:
        torch.set_num_threads(1)
        ensure(torch.cuda.is_available(),"CUDA unavailable")
        torch.cuda.set_device(device.index if device.index is not None else 0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    names = list(ROOTS) if args.dataset=="both" else [args.dataset]
    output = Path(args.output)/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True,exist_ok=False)
    print(output.resolve(),flush=True)
    settings = dict(arguments=vars(args),device=str(device),gpu=torch.cuda.get_device_name(device) if cuda else None,
                    gpu_mib=torch.cuda.get_device_properties(device).total_memory/MB if cuda else None,
                    torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                    numpy=np.__version__,python=platform.python_version(),system=platform.platform(),
                    cuda_version=torch.version.cuda,initialization="random",negative_sampling="cyclic_random",
                    timing="training_only",script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(output/"settings.json",settings)
    print(settings["gpu"] or "CPU",flush=True)
    workloads = {}
    for name in names:
        data = Workload(args,name)
        workloads[name] = data
        print(name,data.info,flush=True)
        if args.preflight:
            for path in data.paths[:8]:
                decode(path,args.size)
        else:
            data.build(args.workers)
        save(output/"datasets.csv",[d.info for d in workloads.values()])
    if args.preflight:
        return
    precisions = ["fp32","amp"] if cuda else ["fp32"]
    locations = ["gpu","cpu"] if cuda else ["cpu"]
    screen = [(m,b,p,"ram",locations[0]) for m in args.models for b in args.batches for p in precisions]
    rows = []
    monitor = Utilization(device)
    try:
        for data in workloads.values():
            benchmark(args,device,data,"screen",screen,1,rows,output,monitor)
        ranks = ranking(rows,"screen",names,1,args)
        ensure(ranks,"No stable shared setting. Inspect trials.csv")
        save(output/"screen.csv",ranks)
        shortlist = ranks[:args.finalists]
        confirm = [(r["model"],r["batch"],r["precision"],s,l) for r in shortlist
                   for s in ("ram","disk") for l in locations]
        for data in workloads.values():
            benchmark(args,device,data,"confirm",confirm,args.repeats,rows,output,monitor)
        final = ranking(rows,"confirm",names,args.repeats,args)
        ensure(final,"No stable confirmation setting. Inspect trials.csv")
        save(output/"ranking.csv",final)
        save(output/"fastest.json",final[0])
        print(json.dumps(final[0],indent=2),flush=True)
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
