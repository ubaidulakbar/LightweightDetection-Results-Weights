import hashlib
from functools import lru_cache
import numpy as np

BASE_POLICIES=('balanced','partial','concentrated','unrestricted')
MATCHED_POLICIES=('matched_partial','matched_concentrated')
MODES=BASE_POLICIES+MATCHED_POLICIES
SIZES={'stamp':5457,'sop':10186}
EPOCHS=80

def check(ok,msg):
    if not ok: raise ValueError(msg)

@lru_cache(maxsize=6)
def original_signs(seed,dataset):
    n=SIZES[dataset]
    signs=np.zeros((80,n),np.int8)
    for e,row in enumerate(signs,1):
        r=np.random.default_rng([seed,int(dataset=='sop'),e,90]).permutation(n)
        row[r[:n//2]]=-1
        row[r[n-n//2:]]=1
    signs.flags.writeable=False
    return signs

@lru_cache(maxsize=6)
def matched_signs(seed,dataset):


    s=original_signs(seed,dataset).copy()
    rng=np.random.default_rng([seed,int(dataset=='sop'),71007])
    if s.shape[1]%2:
        occupied=set()
        for u,v in rng.permutation(80).reshape(40,2):
            x=int(np.flatnonzero(s[u]==0)[0])
            if x in occupied:
                x=int(rng.integers(s.shape[1]))
                while x in occupied:x=int(rng.integers(s.shape[1]))
            occupied.add(x)
            for e in (u,v):
                j=np.flatnonzero(s[e]==0)[0]
                s[e,j],s[e,x]=s[e,x],s[e,j]
    imbalance=s.sum(0)
    check(np.all(imbalance%2==0),'Odd residual in allocation')


    high=np.repeat(np.arange(s.shape[1]),np.maximum(0,imbalance//2))
    low=np.repeat(np.arange(s.shape[1]),np.maximum(0,-imbalance//2))
    check(len(high)==len(low),'Unequal surplus and deficit')
    rng.shuffle(high);rng.shuffle(low)
    for i,j in zip(high,low):
        choices=np.flatnonzero((s[:,i]==1)&(s[:,j]==-1))
        check(len(choices)>0,'Cannot exchange quotas')
        epoch=choices[rng.integers(len(choices))]
        s[epoch,i],s[epoch,j]=-1,1
    check(np.all(s.sum(0)==0) and np.all(s.sum(1)==0),'Unbalanced signed quotas')
    s.flags.writeable=False
    return s

@lru_cache(maxsize=36)
def quotas(seed,dataset,mode):
    n=SIZES[dataset]
    check(seed in (0,1,2) and mode in MODES,'Seed or policy mismatch')
    if mode=='unrestricted':
        a=np.stack([np.random.default_rng([seed,int(dataset=='sop'),e,90]).permutation(np.repeat([0,1],4*n)).reshape(n,8).sum(1) for e in range(1,81)])
    else:
        amplitude=2*BASE_POLICIES.index(mode.removeprefix('matched_'))
        signs=(matched_signs if mode in MATCHED_POLICIES else original_signs)(seed,dataset)
        a=4+amplitude*signs
    a=a.astype(np.uint8)
    check(a.shape==(80,n) and np.all(a.sum(1)==4*n) and np.all(a<=8),'Invalid row quotas')
    if mode in MATCHED_POLICIES or mode=='balanced':
        check(np.all(a.sum(0)==320),'Invalid cumulative allocation')
    if mode in MATCHED_POLICIES:
        delta=2 if mode=='matched_partial' else 4
        for k,expected in [(4-delta,n//2),(4+delta,n//2),(4,n%2)]:
            check(np.all((a==k).sum(1)==expected),'Changed quota histogram')
        check(np.all(np.isin((a==4).sum(0),[0,2])),'Neutral assignment mismatch')
    a.flags.writeable=False
    return a

def audit():
    reports=[]
    for seed in range(3):
        for ds,n in SIZES.items():
            for mode in MODES:
                q=quotas(seed,ds,mode)
                orig=quotas(seed,ds,mode.removeprefix('matched_'))
                totals=q.sum(0)
                reports.append(dict(dataset=ds,seed=seed,mode=mode,identities=n,epochs=80,
                    per_epoch_near=4*n,per_epoch_total=8*n,cumulative_min=int(totals.min()),
                    cumulative_max=int(totals.max()),cumulative_mean=float(totals.mean()),
                    cumulative_sd=float(totals.std()),mean_epoch_variance=float((q/8).var(axis=1).mean()),
                    changed_quota_pct=float(100*(q!=orig).mean()),neutral_assignments=int((q==4).sum()),
                    schedule_sha256=hashlib.sha256(q.tobytes()).hexdigest()))
    return reports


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
    check(neg.shape == (n, 8) and neg.min() >= 0 and neg.max() < n and not (neg == i).any(),
          "Invalid negative identity")
    check(np.all(np.diff(np.sort(neg, axis=1), axis=1) > 0), "Repeated negative")
    check(np.all(np.bincount(neg.ravel(), minlength=n) == 8), "Exposure mismatch")
    check(counts.sum() == 4*n and np.array_equal(mask[i, neg].sum(1), counts), "Allocation mismatch")
