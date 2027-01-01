import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

from allocate_negatives import MODES, quotas
METRICS = ("recall1", "recall5", "recall10", "map", "map_at_r")
EPOCHS = 80
SPLITS = {"stamp": (5457, 606, 3030), "sop": (10186, 1132, 6018)}
CONTRASTS = tuple((i,j) for i in range(len(MODES)) for j in range(i))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, message):
    check(np.allclose(x, y, rtol=0, atol=1e-8), message)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        w.writeheader()
        w.writerows(data)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float), axis=-1)
    n = x.shape[-1]
    return (x * (2*np.arange(1, n+1)-n-1)).sum(-1) / (n*np.maximum(1, x.sum(-1)))


def schedule(seed, dataset, mode, n):
    q=quotas(seed,dataset,mode)
    check(q.shape==(80,n),'Quota table size')
    return q

def split(folder, dataset, config):
    train, val = [rows(folder / (key + "_ids.csv")) for key in ("training", "validation")]
    ids = [r["identity_id"] for r in train + val]
    check(len(set(ids)) == len(ids) and digest(np.array(ids)) == config["identity_hash"], "Identity split mismatch")
    for group in (train, val):
        check(all(i == int(r["index"]) for i, r in enumerate(group)), "Identity order mismatch")
    sizes = np.array([int(r["images"]) for r in train], dtype=np.int64)
    labels = np.repeat(np.arange(len(val)), [int(r["images"]) for r in val])
    if dataset == "stamp":
        labels = np.tile(labels, 5)
    n = len(train)
    check((n, len(val), len(labels)) == SPLITS[dataset], "Unexpected training, validation or query count")
    check(config["train_identities"] == n and config["validation_identities"] == len(val), "Split metadata mismatch")
    mask = None
    if (folder / "neighbours.npy").exists():
        graph = np.load(folder / "neighbours.npy", allow_pickle=False)
        check(digest(graph, sizes) == config["graph"], "Training graph mismatch")
        mask = np.zeros((n, n), bool)
        mask[np.arange(n)[:, None], graph] = True
    return sizes, labels, mask


def validation(folder, labels, item, last, dataset):
    with np.load(folder / "validation.npz", allow_pickle=False) as z:
        check(tuple(z["metric_names"]) == METRICS and np.array_equal(z["labels"], labels), "Query order or metric mismatch")
        m = z["metrics"].astype(float)
    check(m.shape == (len(labels), 5) and ((m >= 0) & (m <= 1)).all(), "Invalid validation scores")
    hits = m[:, :3]
    check(np.isin(hits, [0, 1]).all() and (np.diff(hits, axis=1) >= 0).all(), "Invalid query hits")
    if dataset == "stamp":
        close(m[:, 0], m[:, 4], "Stamp mAP@R differs from R@1")
    result = {}
    for k, value in zip(METRICS, m.mean(0)):
        close(value, item[k], k + " differs from summary.json")
        close(value, float(last[k]), k + " differs from history.csv")
        result[k + "_pct"] = 100 * value
    result.update({k + "_hits": int(x) for k, x in zip(METRICS, hits.sum(0))})
    result["queries"] = len(labels)
    return result


def identities(folder, counts, h, item):
    packed = folder / "identity_epochs.npz"
    if not packed.exists():
        return None
    with np.load(packed, allow_pickle=False) as z:
        data = {k: z[k] for k in ("near_count", "active_count", "applied_active", "seen", "near_seen", "near_active_count")}
    check(all(a.shape == counts.shape for a in data.values()), "Invalid identity array shape")
    check(np.array_equal(counts, data["near_count"]), "Identity quotas differ from training schedule")
    a, b, seen = (data[k] for k in ("active_count", "applied_active", "seen"))
    check(((b <= a) & (b <= seen) & (seen <= 8) & (a <= 8)).all(), "Invalid active counts")
    close(a.mean(1)/8, h["active"], "Active rate mismatch")
    close(data["near_active_count"].mean(1)/4, h["near_active"], "Near active rate mismatch")
    close((8-seen).sum(1), h["skipped_triplets"], "Skipped count mismatch")
    for key in ("active_count", "applied_active"):
        x = data[key]
        close((x > 0).mean(1), h[key+"_coverage"], key + " coverage mismatch")
        close(gini(x), h[key+"_gini"], key + " Gini mismatch")
    close(gini(a.sum(0)), item["cumulative_active_gini"], "Cumulative Gini mismatch")
    close((a.sum(0) == 0).mean(), item["cumulative_zero_fraction"], "Cumulative coverage mismatch")
    return data


def audit_pairs(folder, seed, dataset, sizes, mask, counts, history, data):
    n = len(sizes)
    files = [folder / "local" / f"{e:03}.npz" for e in range(1, EPOCHS+1)]
    available = sum(int(p.is_file()) for p in files)
    if available != EPOCHS:
        return {"pair_epochs_found": available, "pair_epochs_checked": 0}
    seen = np.zeros((n, n), dtype=bool)
    owner = np.repeat(np.arange(n), sizes)
    distinct = np.zeros((2, n), dtype=int)
    for e, (file, row, quota) in enumerate(zip(files, history, counts)):
        with np.load(file, allow_pickle=False) as z:
            src, neg, near, idx, t, used = (z[k] for k in ("source", "negative", "near", "image_indices", "triplet_stats", "applied"))
        tag = f" at epoch {e+1}"
        check(src.shape == neg.shape == near.shape == used.shape == (8*n,) and t.shape == idx.shape == (8*n, 3), "Shape mismatch" + tag)
        check(near.dtype == used.dtype == bool and np.isfinite(t).all(), "Invalid triplet data" + tag)
        check(((neg >= 0) & (neg < n) & (src != neg)).all() and (np.bincount(neg, minlength=n) == 8).all(), "Negative exposure mismatch" + tag)
        order = np.random.default_rng([seed, int(dataset == "sop"), e+1]).permutation(8*n)
        check(np.array_equal(order//8, src), "Anchor order mismatch" + tag)
        negs = np.empty(8*n, np.int32)
        negs[order] = neg
        check(digest(negs) == row["negative_hash"] and (np.diff(np.sort(negs.reshape(n, 8)), axis=1) > 0).all(), "Repeated or changed assignment" + tag)
        check((idx >= 0).all() and (idx < len(owner)).all() and (owner[idx[:, :2]] == src[:, None]).all() and (owner[idx[:, 2]] == neg).all(), "Image identity mismatch" + tag)
        if dataset == "sop":
            check((idx[:, 0] != idx[:, 1]).all(), "SOP self-positive" + tag)
        if mask is not None:
            check(np.array_equal(mask[src, neg], near), "Neighbour mismatch" + tag)
        close(np.bincount(src[near], minlength=n), quota, "Near quota mismatch" + tag)
        active = t[:, 0] > 0
        close(active.mean(), float(row["active"]), "Triplet activity mismatch" + tag)
        close((~used).sum(), int(row["skipped_triplets"]), "Skipped triplets mismatch" + tag)
        if data is not None:
            for key, sel in (("active_count", active), ("applied_active", active & used), ("seen", used), ("near_seen", near & used), ("near_active_count", near & active)):
                close(np.bincount(src[sel], minlength=n), data[key][e], key + " mismatch" + tag)
        new = ~seen[src, neg]
        for i, sel in enumerate((near, ~near)):
            distinct[i] += np.bincount(src[new & sel], minlength=n)
        seen[src, neg] = True
    return dict(pair_epochs_found=available, pair_epochs_checked=EPOCHS,
                distinct_near_per_id=distinct[0].mean(), distinct_other_per_id=distinct[1].mean(),
                distinct_pairs_per_id=distinct.sum(0).mean(), distinct_pairs_sd=distinct.sum(0).std(),
                repeat_near_pct=100*(1-distinct[0].mean()/(4*EPOCHS)),
                repeat_other_pct=100*(1-distinct[1].mean()/(4*EPOCHS)))


def run(folder, seed, dataset, mode, config, sizes, labels, mask, reference, phases, strata, curves):
    n = len(sizes)
    item = read(folder / "summary.json")
    key = dict(dataset=dataset, seed=seed, mode=mode)
    check(all(item[k] == v for k, v in key.items()) and item["epoch"] == EPOCHS, "Run identity or epoch mismatch")
    if (folder / "run.json").exists():
        check(read(folder / "run.json") == dict(config=config, seed=seed, mode=mode), "Run metadata mismatch")
    history = rows(folder / "history.csv")
    check([int(r["epoch"]) for r in history] == list(range(1, EPOCHS+1)), "Incomplete epoch sequence")
    paired = (item["initial_hash"], [(r["pair_hash"], r["inventory_hash"], r["lr"]) for r in history])
    check(reference is None or reference == paired, "Initial weights, pairs, inventory or learning rates differ")
    check(len({r["negative_hash"] for r in history}) == EPOCHS, "Repeated assignment")
    scores = validation(folder, labels, item, history[-1], dataset)
    h = {k: np.array([float(r[k]) for r in history]) for k in history[0] if not k.endswith("_hash") and k not in METRICS}
    check(all(np.isfinite(x).all() for x in h.values()), "Nonfinite history")
    for k, target in dict(triplets=8*n, similar_share=.5, exposure_min=8, exposure_max=8, repeated_pairs=0).items():
        close(h[k], target, k + " mismatch")
    counts = schedule(seed, dataset, mode, n)
    for i in range(9):
        close((counts == i).sum(1), h[f"count_{i}"], f"Quota {i} mismatch")
    close((counts/8).var(1), h["allocation_variance"], "Allocation variance mismatch")
    close(counts.sum(0).std(), item["cumulative_near_sd"], "Cumulative allocation mismatch")
    close(h["skipped_updates"].sum(), item["skipped_updates"], "Skipped update mismatch")
    close(h["hard"] + h["semi_hard"], h["active"], "Difficulty mixture mismatch")
    close((h["near_active"] + h["other_active"])/2, h["active"], "Activity strata mismatch")
    data = identities(folder, counts, h, item)
    pairs = audit_pairs(folder, seed, dataset, sizes, mask, counts, history, data)
    tracks = {k+"_pct": 100*h[k] for k in ("active", "near_active", "other_active", "hard", "semi_hard", "active_count_coverage", "applied_active_coverage")}
    tracks.update({k: h[k] for k in ("active_count_gini", "applied_active_gini", "loss", "allocation_variance", "similarity_mean", "ks_vs_balanced", "wasserstein_vs_balanced", "near_wasserstein_vs_balanced", "other_wasserstein_vs_balanced")})
    tracks["near_minus_other_active_pp"] = tracks["near_active_pct"] - tracks["other_active_pct"]
    extra = {}
    if data is not None:
        applied, total = data["applied_active"], data["seen"]
        tracks["applied_active_pct"] = 100*applied.sum(1)/total.sum(1)
        tracks["applied_near_share_pct"] = 100*data["near_seen"].sum(1)/total.sum(1)
        extra.update(cumulative_applied_gini=gini(applied.sum(0)), mean_epochs_active=(applied > 0).sum(0).mean(),
                     cumulative_applied_zero_pct=100*(applied.sum(0) == 0).mean())
        for q in np.unique(counts):
            select = counts == q
            strata.append(dict(**key, near_quota=int(q), identity_epochs=int(select.sum()),
                               active_pct=100*data["active_count"][select].mean()/8,
                               applied_coverage_pct=100*(applied[select] > 0).mean(),
                               mean_applied_active=applied[select].mean()))
    for e, row in enumerate(history):
        curves.append(dict(**key, epoch=e+1, **{k: v[e] for k, v in tracks.items()},
                           **{k+"_pct": 100*float(row[k]) for k in METRICS if row[k]}))
    for start in range(0, EPOCHS, 20):
        end = min(start+20, EPOCHS)
        phases.append(dict(**key, first_epoch=start+1, last_epoch=end, **{k: v[start:end].mean() for k, v in tracks.items()}))
    result = dict(**key, **scores, **{k: v.mean() for k, v in tracks.items()}, **extra, **pairs,
                  cumulative_near_sd=item["cumulative_near_sd"], cumulative_active_gini=item["cumulative_active_gini"],
                  cumulative_zero_pct=100*item["cumulative_zero_fraction"], skipped_updates=item["skipped_updates"],
                  skipped_triplets_pct=100*h["skipped_triplets"].sum()/(8*n*EPOCHS),
                  identity_arrays_checked=int(data is not None), graph_present=int(mask is not None),
                  checkpoint_present=int((folder / "last.pt").is_file()))
    return result, paired


def bootstrap(base, dataset, seeds, labels):
    sizes = np.bincount(labels)
    n = len(sizes)
    sums = np.zeros((n, len(MODES), len(METRICS)))
    for seed in seeds:
        for j, mode in enumerate(MODES):
            path = base / f"seed_{seed}" / dataset / mode / "validation.npz"
            with np.load(path, allow_pickle=False) as data:
                np.add.at(sums[:, j], labels, data["metrics"])
    sums *= 100 / len(seeds)
    rng = np.random.default_rng(7421 + int(dataset == "sop"))
    samples = []
    for _ in range(50):
        picks = rng.integers(n, size=(200, n))
        samples.append(sums[picks].sum(1)/sizes[picks].sum(1)[:, None, None])
    return np.concatenate(samples)


def describe(values, seeds):
    return {**{f"seed_{s}": v for s, v in zip(seeds, values)}, "mean": np.mean(values),
            "sample_sd": np.std(values, ddof=1) if len(seeds) > 1 else ""}


def summarize(results, dataset, seeds, boot, means, differences, lines):
    lookup = {(r["mode"], r["seed"]): r for r in results if r["dataset"] == dataset}
    shared = set.intersection(*(set(r) for r in lookup.values()))
    exclude = {"dataset", "seed", "mode", "queries", "pair_epochs_found", "pair_epochs_checked",
               "identity_arrays_checked", "graph_present", "checkpoint_present"}
    metrics = [m+"_pct" for m in METRICS]
    lines.extend(["", dataset.upper(), "Mode  R1%  mAP%  Active%  Coverage%  Gini  CumGini  NearSD  DistinctNear/ID"])
    table = {}
    for i, mode in enumerate(MODES):
        table[i] = {}
        for k in sorted(shared-exclude):
            values = np.array([lookup[mode, s][k] for s in seeds], dtype=float)
            table[i][k] = values
            row = dict(dataset=dataset, mode=mode, metric=k, **describe(values, seeds))
            if k in metrics:
                row["identity_ci_low"], row["identity_ci_high"] = np.quantile(boot[:, i, metrics.index(k)], [.025, .975])
            means.append(row)
        fields = ["recall1_pct", "map_pct", "active_pct", "active_count_coverage_pct", "active_count_gini", "cumulative_active_gini", "cumulative_near_sd", "distinct_near_per_id"]
        lines.append(mode + "  " + "  ".join(f"{table[i][k].mean():.4f}" if k in shared else "NA" for k in fields))
    lines.append("Mode | R1% by seed | Allocation variance by seed")
    for i, mode in enumerate(MODES):
        values = " ".join(f"{x:.4f}" for x in table[i]["recall1_pct"])
        variance = " ".join(f"{x:.8f}" for x in table[i]["allocation_variance"])
        lines.append(f"{mode} | {values} | {variance}")
    lines.append("Paired R1 differences (pp) in seed order | mean [95% identity CI] | mean mAP difference (pp)")
    for i, j in CONTRASTS:
        for k in table[i]:
            diff = table[i][k]-table[j][k]
            row = dict(dataset=dataset, first=MODES[i], second=MODES[j], metric=k,
                       unit="pp" if k.endswith("_pct") or k.endswith("_pp") else "native",
                       **describe(diff, seeds), positive_seeds=int((diff > 0).sum()), negative_seeds=int((diff < 0).sum()))
            if k in metrics:
                a = metrics.index(k)
                lo, hi = np.quantile(boot[:, i, a]-boot[:, j, a], [.025, .975])
                row.update(identity_ci_low=lo, identity_ci_high=hi)
                if a == 0:
                    per_seed = " ".join(f"{x:+.2f}" for x in diff)
                    dm = (table[i]["map_pct"]-table[j]["map_pct"]).mean()
                    lines.append(f"{MODES[i]} - {MODES[j]}  {per_seed} | {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {dm:+.2f}")
            differences.append(row)
    for k in ("active_count_coverage_pct", "applied_active_coverage_pct", "active_count_gini", "cumulative_active_gini"):
        diff = table[2][k]-table[0][k]
        lines.append("concentrated - balanced " + k + "  " + " ".join(f"{x:+.4f}" for x in diff))


def analyse(base, out, seeds):
    results, means, differences, phases, strata, curves, lines = [], [], [], [], [], [], []
    for dataset in SPLITS:
        baseline = None
        starts = set()
        for seed in seeds:
            folder = base / f"seed_{seed}" / dataset
            config = read(folder / "settings.json")
            check(config["dataset"] == dataset and config["epochs"] == EPOCHS and config["initialization"] == "random"
                  and config["selection"] == "fixed_final_epoch", f"Unexpected protocol in {folder}")
            if baseline is None:
                baseline = config
            check(config == baseline, f"Different settings across seeds in {folder}")
            sizes, labels, mask = split(folder, dataset, config)
            reference = None
            for mode in MODES:
                path = folder / mode
                print("Checking", path, flush=True)
                try:
                    result, reference = run(path, seed, dataset, mode, config, sizes, labels, mask, reference, phases, strata, curves)
                except Exception as exc:
                    raise ValueError(f"{path} - {exc}") from exc
                results.append(result)
            check(reference[0] not in starts, "Different seeds have identical initial weights")
            starts.add(reference[0])
            del mask
        print("Resampling validation identities for", dataset, flush=True)
        boot = bootstrap(base, dataset, seeds, labels)
        summarize(results, dataset, seeds, boot, means, differences, lines)
    n = len(results)
    packed = sum(r["identity_arrays_checked"] for r in results)
    raw = sum(r["pair_epochs_checked"] == EPOCHS for r in results)
    graphs = sum(r["graph_present"] for r in results)
    checkpoints = sum(r["checkpoint_present"] for r in results)
    status = "Full three-seed validation" if len(seeds) == 3 else "Partial validation"
    header = [f"Supervision | {status} | Seeds {', '.join(map(str, seeds))} | Epoch {EPOCHS}",
              f"History, quotas and query scores checked for {n} runs. Identity arrays {packed}/{n}. Raw pair logs {raw}/{n}. Graphs {graphs}/{n}. Checkpoints present {checkpoints}/{n}.",
              "Means across seeds. Activity, coverage and Gini are epoch means. CumGini uses total active triplets per anchor identity.",
              "NearSD uses cumulative assigned near counts. Repeat rates count every occurrence after the first for each directed pair.",
              "Intervals resample validation identities 10000 times, conditional on observed seeds and fixed galleries. No test data used."]
    if raw != n or packed != n or graphs != n:
        header.append("Limited audit. See runs.csv for missing data. Metrics without complete paired data are omitted from comparisons.")
    for name, records in (("runs", results), ("summary", means), ("paired_differences", differences),
                          ("phases", phases), ("epochs", curves), ("quota_activity", strata)):
        if records:
            write(out / (name+".csv"), records)
    if not strata:
        write(out / "quota_activity.csv", [{"status": "identity_epochs.npz unavailable"}])
    return "\n".join(header+lines)+"\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("experiment/models"))
    parser.add_argument("--output", type=Path, default=Path("experiment/supervision"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    args = parser.parse_args()
    seeds = sorted(set(args.seeds))
    dest = args.output if len(seeds) == 3 else args.output / ("seeds_" + "_".join(map(str, seeds)))
    check(not dest.resolve().is_relative_to(args.input.resolve()), "Keep Supervision outside the training folder")
    dest.mkdir(exist_ok=True, parents=True)
    summary = dest / "summary.txt"
    summary.write_text("Analysis in progress. Disregard any earlier CSV files until completion.\n", encoding="utf-8")
    try:
        message = analyse(args.input, dest, seeds)
    except Exception as exc:
        message = f"CHECK FAILED | {type(exc).__name__} | {exc}\nDisregard earlier tables. Check the source files before drawing conclusions.\n"
        summary.write_text(message, encoding="utf-8")
        print(message, file=sys.stderr)
        return 1
    summary.write_text(message, encoding="utf-8")
    print(message)
    print("Saved", summary.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
