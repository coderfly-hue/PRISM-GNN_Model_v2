"""Evaluate one method, task and setting. See README.md for metric definitions."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import hashlib

import numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, auc

PROTOCOL = json.loads((Path(__file__).resolve().parents[1]/"configs/protocol.json").read_text(encoding="utf-8"))
SEEDS = PROTOCOL["seeds"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def records(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f,strict=True)
        require(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames),"missing/duplicate columns")
        for r in reader:
            require(None not in r and None not in r.values(),"inconsistent CSV row")
            yield r


def check_partition(path, task):
    p=Path(path)
    report=json.loads((p.parent/"report.json").read_text(encoding="utf-8"))
    require(report["task"]==task,"wrong task in split report")
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    require(report["output_sha256"]["assignments.csv"]==digest,"assignments differ from split report; run verify")
    return report


def load(path, split, task):
    C=PROTOCOL["tasks"][task]["n_classes"]
    roles=["test"] if C==15 else ["val","test"]
    truth={}
    optional_val={}
    seen_val=set()
    for r in records(split):
        if C==15 and r["role"]=="val":
            optional_val[int(r["fold"]),"val",r["sample_id"]]=int(r["label"])
        if r["role"] in roles:
            key=(int(r["fold"]),r["role"],r["sample_id"])
            require(key not in truth,"duplicate assignment")
            truth[key]=(int(r["label"]),r["group_id"])
    probs={}
    files=sorted(Path(path).glob("**/predictions.csv")) if Path(path).is_dir() else [path]
    for file in files:
        for r in records(file):
            key=(int(r["fold"]),r["role"],r["sample_id"])
            seed=int(r["seed"])
            if C==15 and r["role"]=="val":
                require(key in optional_val and seed in SEEDS,"invalid optional validation ID, fold or seed")
                require((key,seed) not in seen_val,"duplicate validation prediction")
                seen_val.add((key,seed))
                if "label" in r:
                    require(int(r["label"])==optional_val[key],"validation label mismatch")
                x=[float(r[f"p{i}"]) for i in range(C)]
                require(all(0<=v<=1 for v in x) and abs(sum(x)-1)<1e-5,"invalid validation probability vector")
                continue
            require(key in truth and seed in SEEDS,"unknown subject, role, fold or seed")
            require((key,seed) not in probs,"duplicate prediction, keep only one experiment")
            if "label" in r:
                require(int(r["label"])==truth[key][0],"label mismatch")
            x=[float(r[f"p{i}"]) for i in range(C)]
            require(all(0<=v<=1 for v in x) and abs(sum(x)-1)<1e-5,"invalid probability vector")
            probs[key,seed]=x
    require(len(probs)==len(truth)*len(SEEDS) and truth,"missing predictions or seeds")
    keys=sorted(truth)
    f=np.array([k[0] for k in keys])
    roles=np.array([k[1] for k in keys])
    labels=np.array([truth[k][0] for k in keys])
    groups=np.array([truth[k][1] for k in keys])
    arr=np.array([[probs[k,s] for s in SEEDS] for k in keys])
    return f,roles,labels,groups,arr


def roc_auc(y,p):
    m=int(y.sum())
    n=len(y)-m
    require(m and n,"AUC requires both classes")
    return float((rankdata(p)[y==1].sum()-m*(m+1)/2)/(m*n))


def threshold(y,p):
    require(len(np.unique(y))==2,"validation requires both classes")
    fp,tp,t=roc_curve(y,p,drop_intermediate=False)
    valid=np.isfinite(t)&(t<=1)
    j=(tp-fp)[valid]
    return float(np.max(t[valid][np.isclose(j,j.max(),atol=1e-12,rtol=0)]))


def binary(y,p,t):
    tn,fp,fn,tp=np.bincount(2*y+(p>=t),minlength=4).astype(float)
    se=tp/(tp+fn)
    sp=tn/(tn+fp)
    return {"accuracy":(tp+tn)/len(y),"sensitivity":se,"specificity":sp,"bacc":(se+sp)/2,
            "precision":tp/(tp+fp) if tp+fp else 0.,"f1":2*tp/(2*tp+fp+fn),
            "mcc":(tp*tn-fp*fn)/(np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))+1e-8)}


def calibration(y,p,bins):
    conf=np.maximum(p,1-p)
    hit=(p>0.5)==y
    idx=np.minimum((conf*bins).astype(int),bins-1)
    return {"brier":float(np.mean((p-y)**2)), "ece":float(np.abs(np.bincount(idx,weights=hit-conf)).sum()/len(y)),
            "bins":bins}


def describe(a):
    return {"by_seed":dict(zip(map(str,SEEDS),map(float,a))),"mean":float(np.mean(a)),"sample_sd":float(np.std(a,ddof=1))}


def summarize(data, task, bins=15):
    f,role,y,g,P=data
    if task=="scanobjectnn":
        hit=P.argmax(axis=-1)==y[:,None]
        m=np.array([hit[y==j].mean(axis=0) for j in range(15)])
        return {"oa_pct":describe(100*hit.mean(axis=0)),"macc_pct":describe(100*m.mean(axis=0))}
    p=P[:,:,1].mean(axis=1)
    test=role=="test"
    folds=[]
    for j in range(1,6):
        a,b=(f==j)&(role=="val"), (f==j)&test
        t=threshold(y[a],p[a])
        folds.append(dict(fold=j,threshold=t,auc=roc_auc(y[b],p[b]),**binary(y[b],p[b],t)))
    pooled_y=y[test]
    pooled_p=p[test]
    prec,rec,_=precision_recall_curve(pooled_y,pooled_p)
    metrics={"auc":roc_auc(pooled_y,pooled_p),"auprc_ap":float(average_precision_score(pooled_y,pooled_p)),
             "auprc_trapezoid":float(auc(rec,prec))}
    if task=="ideas_outcome":
        metrics.update(calibration(pooled_y,pooled_p,bins))
    return {"pooled_oof":metrics, "folds":folds,
            "fold_mean":{k:float(np.mean([v[k] for v in folds])) for k in binary(y[test],p[test],0.5)},
            "single_seed_pooled_auc":describe([roc_auc(pooled_y,q) for q in P[test,:,1].T])}


def delong_p(y,p,q):
    # Paired U-statistic, two-sided. Complements the bootstrap for IDEAS only.
    def components(a):
        d=a[y==1,None]-a[y==0][None,:]
        m=(d>0)+0.5*(d==0)
        return m.mean(axis=0),m.mean(axis=1)
    x,z=[a-b for a,b in zip(components(p),components(q))]
    v=x.var(ddof=1)/len(x)+z.var(ddof=1)/len(z)
    return float(2*norm.sf(abs(x.mean())/np.sqrt(v))) if v>0 else None


def holm(pvals):
    indices=np.argsort(pvals)
    scaled=np.asarray(pvals)[indices]*np.arange(len(indices),0,-1)
    adj=np.empty(len(indices))
    adj[indices]=np.minimum(1,np.maximum.accumulate(scaled))
    return adj.tolist()


def paired(data, other, task, seed, reps=2000):
    f,role,y,g,P=data
    m=role=="test"
    f,y,g,P,Q=f[m],y[m],g[m],P[m],other[-1][m]
    require(all(g),"source / patient / original object IDs required for bootstrap")
    strata=defaultdict(lambda:defaultdict(list))
    scan=task=="scanobjectnn"
    for i in range(len(y)):
        k=(f[i],y[i]) if task.startswith("ideas") else (f[i],)
        strata[k][g[i]].append(i)
    units=[list(v.values()) for v in strata.values()]
    if scan:
        diff=100.0*((P.argmax(-1)==y[:,None]).mean(1)-(Q.argmax(-1)==y[:,None]).mean(1))
        def stat(i):
            return diff[i].mean()
    else:
        p,q=P[:,:,1].mean(1),Q[:,:,1].mean(1)
        def stat(i):
            return roc_auc(y[i],p[i])-roc_auc(y[i],q[i])
    point=stat(np.arange(len(y)))
    rng=np.random.default_rng(seed)
    samples=[]
    tries=0
    while len(samples)<reps and tries<reps*3:
        tries+=1
        idx=np.concatenate([block[j] for block in units for j in rng.integers(0,len(block),size=len(block))])
        if not scan and len(np.unique(y[idx]))<2:
            continue
        samples.append(stat(idx))
    require(len(samples)==reps,"too few valid paired bootstrap replicates")
    out={"metric":"OA percentage points" if scan else "pooled AUC","difference_first_minus_second":float(point),
         "percentile_ci_95":np.percentile(samples,[2.5,97.5]).tolist(),"replicates":reps,
         "resampled_degenerate":tries-reps,"bootstrap_seed":seed}
    if task.startswith("ideas"):
        out["delong_p_unadjusted"]=delong_p(y,p,q)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task",required=True,choices=PROTOCOL["tasks"])
    for k in ["assignments","predictions","out"]:
        ap.add_argument("--"+k,required=True,type=Path)
    ap.add_argument("--compare",type=Path,help="paired comparator from exactly the same experiment protocol")
    ap.add_argument("--bootstrap-seed",type=int)
    ap.add_argument("--bins",type=int,default=15)
    args=ap.parse_args()
    require(args.bins>0,"bins must be positive")
    report=check_partition(args.assignments,args.task)
    data=load(args.predictions,args.assignments,args.task)
    result={"task":args.task,"split_status":report["status"],"split_warnings":report["warnings"],
            "split_sha256":report["output_sha256"]["assignments.csv"],"metrics":summarize(data,args.task,args.bins)}
    if args.compare:
        require(args.bootstrap_seed is not None,"specify a new --bootstrap-seed and record it")
        other=load(args.compare,args.assignments,args.task)
        result["paired"]=paired(data,other,args.task,args.bootstrap_seed)
    with args.out.open("x",encoding="utf-8") as h:
        json.dump(result,h,ensure_ascii=False,indent=2,allow_nan=False)
    print("Wrote",args.out)


if __name__=="__main__":
    main()
