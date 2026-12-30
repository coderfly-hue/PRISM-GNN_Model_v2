"""Run a single experiment for one fold and one training seed."""
import argparse
import csv
import importlib
import json
import random
import sys
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.plan import build,lr_at,read
from evaluation.evaluate import check_partition,records,require
from preprocess import clinical,points
from preprocess.common import unique_rows


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FoldData:
    def __init__(self, a, cfg):
        self.args,self.cfg,self.epoch=a,cfg,1
        self.prior_sources={}
        self.split=check_partition(a.assignments,cfg["task"])
        self.rows=[r for r in records(a.assignments) if int(r["fold"])==a.fold]
        self.ids={role:[r["sample_id"] for r in self.rows if r["role"]==role]
                  for role in ("train","val","test")}
        self.y={r["sample_id"]:int(r["label"]) for r in self.rows}
        self.counts=np.bincount(self.labels("train"),minlength=cfg["n_classes"])
        require(np.min(self.counts)>0,"training data lacks classes")
        self.weights=(self.counts.sum()/(len(self.counts)*self.counts)
                      if len(self.counts)==2 else np.ones(len(self.counts)))
        self.schema=self.mapping=self.graph=None
        if cfg["clinical"]:
            require(a.clinical,"clinical file is required")
            setting=cfg["setting"]
            table=unique_rows(a.clinical,clinical.FIELDS[setting])
            self.schema=clinical.fit([table[s] for s in self.ids["train"]],setting,a.frequency_type)
            self.encoded={s:clinical.encode(table[s],self.schema) for s in self.y}
        if cfg["n_points"]:
            require(a.index,"point index required")
            rows=unique_rows(a.index,["path"])
            self.paths={s:(a.index.parent/rows[s]["path"]).resolve() for s in self.y}
            require(len(set(self.paths.values()))==len(self.y) and all(p.is_file() for p in self.paths.values()),
                    "missing/repeated point file")
        if cfg["external_atlas"]:
            require(a.atlas_map,"validated --atlas-map required")
            self.mapping=points.read_map(a.atlas_map)
            if cfg["kind"]=="prism":
                require(a.region_prior,"supply --region-prior (32x32 NPY) for GP/M")
                self.graph=np.load(a.region_prior,allow_pickle=False)
        else:
            require(not a.atlas_map and not a.region_prior,"unexpected atlas for a no-prior protocol")
        if a.region_prior and cfg["kind"]!="prism":
            raise ValueError("region prior matrix is reserved for GP/M")

    def labels(self,role):
        return np.array([self.y[s] for s in self.ids[role]],dtype=np.int64)

    def sample(self,role,i):
        s=self.ids[role][i]
        item={}
        if self.cfg["n_points"]:
            with np.load(self.paths[s],allow_pickle=False) as raw:
                v=points.process(raw,task=self.cfg["task"],role=role,sample_id=s,sampling=self.cfg["sampling"],
                                 sample_seed=self.args.sample_seed,seed=self.args.seed,epoch=self.epoch,
                                 mapping=self.mapping,region_prior=self.graph,vertical=self.args.vertical,
                                 sigma_p=self.args.sigma_p)
            self.prior_sources[s]=json.loads(str(v["metadata"]))["prior_source"]
            keys={"features"}
            if self.cfg["kind"]=="prism":
                keys.update(["frames","anchors","internal_pca","initial_assignment","region_prior"])
            if self.mapping is not None:
                keys.add("prior")
            item={k:v[k] for k in keys if k in v}
        if self.schema:
            for key,suffix in (("clinical",""),("observed","__observed")):
                item[key]=np.asarray([self.encoded[s][c+suffix] for c in self.schema["fields"]],dtype=np.float32)
        return item,self.y[s]

    def tree_features(self,role):
        # One-hot encoding using only training vocabulary; IDs 0/1 reserved.
        cols=[]
        for c,spec in self.schema["parameters"].items():
            x=np.array([self.encoded[s][c] for s in self.ids[role]])
            if spec["kind"]=="categorical":
                cols.append(np.eye(len(spec["vocabulary"])+2)[x.astype(int)])
            else:
                cols.append(x[:,None])
            cols.append(np.array([self.encoded[s][c+"__observed"] for s in self.ids[role]])[:,None])
        return np.concatenate(cols,axis=1)


def save_predictions(a, data, probs):
    with (a.out/"predictions.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["fold","role","sample_id","seed"]+[f"p{i}" for i in range(data.cfg["n_classes"])])
        for role,arr in probs.items():
            require(arr.shape==(len(data.ids[role]),data.cfg["n_classes"]) and np.isfinite(arr).all(),"bad probabilities")
            for s,vector in zip(data.ids[role],arr):
                w.writerow([a.fold,role,s,a.seed,*vector])


def clinical_mlp(cfg,schema):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            m=cfg["model_settings"]
            self.emb=nn.ModuleDict()
            width=len(schema["fields"])
            for c,spec in schema["parameters"].items():
                if spec["kind"]=="categorical":
                    self.emb[c]=nn.Embedding(len(spec["vocabulary"])+2,m["embedding_dim"])
                    width+=m["embedding_dim"]
                else:
                    width+=1
            layers=[]
            for h in m["hidden_dims"]:
                layers.extend([nn.Linear(width,h),nn.ReLU(),nn.Dropout(m["dropout"])])
                width=h
            self.head=nn.Sequential(*layers,nn.Linear(width,2))

        def forward(self,b):
            x=b["clinical"]
            parts=[self.emb[c](x[:,i].long()) if c in self.emb else x[:,i:i+1]
                   for i,c in enumerate(schema["fields"])]
            return {"logits":self.head(torch.cat(parts+[b["observed"]],dim=1))}
    return Net()


def run(a, data, factory):
    cfg=data.cfg
    if cfg["method"]=="clinical_xgboost":
        import xgboost
        kw=dict(cfg["model_settings"])
        kw["colsample_bytree"]=kw.pop("column_sampling_ratio")
        model=xgboost.XGBClassifier(random_state=a.seed,n_jobs=1,**kw)
        model.fit(data.tree_features("train"),data.labels("train"))
        model.save_model(str(a.out/"tree.json"))
        save_predictions(a,data,{r:model.predict_proba(data.tree_features(r)) for r in ("val","test")})
        return {"xgboost":xgboost.__version__,"trees":kw["n_estimators"],"weighting":"unweighted"}

    import torch
    from torch.utils.data import DataLoader,WeightedRandomSampler
    from training.objective import objective
    opt_cfg=cfg["training"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp=opt_cfg["mixed_precision"] and device.type=="cuda"
    weights=torch.tensor(data.weights,dtype=torch.float32,device=device)
    model=factory(cfg,data.schema).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=opt_cfg["learning_rate"],weight_decay=opt_cfg["weight_decay"],
                          betas=(0.9,0.999),eps=1e-8)
    scaler=torch.cuda.amp.GradScaler(enabled=amp)

    class Dataset:
        def __init__(self,role):
            self.role=role

        def __len__(self):
            return len(data.ids[self.role])

        def __getitem__(self,i):
            return data.sample(self.role,i)

    generator=torch.Generator().manual_seed(a.seed)
    sampler=None
    if opt_cfg["train_sampler"]=="class_balanced":
        y=data.labels("train")
        sampler=WeightedRandomSampler(1./data.counts[y],len(y),replacement=True,generator=generator)
    loaders={role:DataLoader(Dataset(role),batch_size=opt_cfg["batch_size"],
                             shuffle=(role=="train" and sampler is None),
                             sampler=sampler if role=="train" else None,num_workers=0,
                             generator=generator,drop_last=False) for role in data.ids}

    from training.graphs import graph_stats
    validation_graph = {}

    @torch.no_grad()
    def predict(role):
        model.eval()
        chunks=[]
        graphs=[]
        for inputs,_ in loaders[role]:
            x={k:v.to(device) for k,v in inputs.items()}
            output=model(x)
            chunks.append(output["logits"].float().softmax(-1).cpu().numpy())
            if role=="val" and cfg["kind"]=="prism" and "adjacency" in output:
                graphs.append(output["adjacency"].detach().cpu())
        if graphs:
            validation_graph.update(graph_stats(torch.cat(graphs)))
        return np.concatenate(chunks)

    best=-np.inf
    bestepoch=0
    with (a.out/"history.csv").open("x",newline="",encoding="utf-8") as f:
        log=csv.writer(f)
        log.writerow(["epoch","learning_rate","train_loss","val_"+opt_cfg["select"]])
        for e in range(1,opt_cfg["max_epochs"]+1):
            model.train()
            data.epoch=e
            lr=lr_at(e,opt_cfg)
            for group in opt.param_groups:
                group["lr"]=lr
            total=n=0
            for inputs,labels in loaders["train"]:
                x={k:v.to(device) for k,v in inputs.items()}
                labels=labels.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=amp):
                    out=model(x)
                loss,_=objective(out,x,labels,weights,cfg)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),opt_cfg["gradient_norm_clip"])
                scaler.step(opt)
                scaler.update()
                total+=loss.item()*len(labels)
                n+=len(labels)
            p=predict("val")
            y=data.labels("val")
            score=float(roc_auc_score(y,p[:,1]) if cfg["n_classes"]==2 else (p.argmax(-1)==y).mean())
            log.writerow([e,lr,total/n,score])
            f.flush()
            if score>best:
                best,bestepoch=score,e
                torch.save(model.state_dict(),a.out/"best.pt")
            if e-bestepoch>=opt_cfg["early_stopping_patience_epochs"]:
                break
    model.load_state_dict(torch.load(a.out/"best.pt",map_location=device,weights_only=True))
    save_predictions(a,data,{r:predict(r) for r in ("val","test")})
    if validation_graph.get("fraction_rows_self_only")==1.0:
        print("WARNING: no cross-region propagation on validation data at the last stage. Review prior, diagonal and bandwidth.")
    return {"best_validation_graph":validation_graph or None,"pytorch":torch.__version__,"device":str(device),"amp":amp,"best_epoch":bestepoch,
            "best_validation":best,"parameters":sum(p.numel() for p in model.parameters())}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment",required=True,help="experiment column of run_plan.csv")
    ap.add_argument("--fold",type=int,required=True)
    ap.add_argument("--seed",type=int,required=True)
    for key in ["assignments","clinical","index","atlas-map","region-prior","out"]:
        ap.add_argument("--"+key,type=Path,required=(key in ("assignments","out")))
    ap.add_argument("--exclude-self-loops",action="store_true",help="PRISM ablation: mask the diagonal before sparsemax")
    ap.add_argument("--profile", help="PRISM architecture profile from configs/architectures.json")
    ap.add_argument("--factory",help="installed, trusted adapter in module:callable format")
    ap.add_argument("--frequency-type",choices=["categorical","continuous"],default="continuous")
    ap.add_argument("--vertical",choices=["x","y","z"],default="y")
    ap.add_argument("--sigma-p",type=float)
    ap.add_argument("--sample-seed",type=int,default=2026)
    ap.add_argument("--check-only",action="store_true",help="check one sample per role; no learning or predictions")
    a=ap.parse_args()
    cfg=build()[a.experiment]
    require(a.seed in cfg["seeds"] and 1<=a.fold<=cfg["folds"],"unknown seed or fold")
    cfg["implementation_options"]["sigma_p_override"]=a.sigma_p
    if cfg["kind"]=="prism":
        arches=read("configs/architectures.json")
        selected=a.profile or arches["default"]
        require(selected in arches["profiles"],"unknown architecture profile")
        cfg["architecture"]=dict(profile=selected,widths=arches["profiles"][selected],options=arches["options"])
        if a.exclude_self_loops:
            cfg["architecture"]["options"]["self_loops"]=False
        require(arches["options"]["local_frame_neighbors"]==16,"Cached geometry uses k0=16. Rebuild frames if k0 changes.")
    elif a.profile or a.exclude_self_loops:
        raise ValueError("Architecture options only apply to PRISM")
    data=FoldData(a,cfg)
    status={"experiment":a.experiment,"config":cfg,"fold":a.fold,"seed":a.seed,
            "partition_status":data.split["status"],"split_warnings":data.split["warnings"],
            "input_hashes":{k:digest(v) for k,v in vars(a).items() if isinstance(v,Path) and k!="out"},
            "training_counts":data.counts.tolist(),"factory":a.factory,"sample_seed":a.sample_seed,
            "sigma_p_override":a.sigma_p,"vertical":a.vertical,"frequency_type":a.frequency_type,
            "implementation_defaults":read("configs/implementation_defaults.json")["defaults"]}
    if a.check_only:
        status["sample_shapes"]={r:{k:list(v.shape) for k,v in data.sample(r,0)[0].items()} for r in data.ids}
        status["status"]="inputs checked only; NO fit"
    else:
        if cfg["kind"] in ("point","late_fusion"):
            require(a.factory,"provide a reviewed third-party baseline wrapper with --factory")
        if a.factory:
            require(cfg["method"]!="clinical_xgboost","tree runner uses built-in implementation")
            module,name=a.factory.split(":")
            factory=getattr(importlib.import_module(module),name)
        elif cfg["kind"]=="prism":
            from training.prism_reference import build as factory
        else:
            factory=clinical_mlp
    a.out.mkdir(parents=True,exist_ok=False)
    if data.schema:
        (a.out/"fitted.json").write_text(json.dumps(data.schema,indent=2),encoding="utf-8")
    if not a.check_only:
        status["result"]=run(a,data,factory)
        status["status"]="training completed"
    if data.prior_sources:
        from collections import Counter
        status["prior_source_by_unique_seen_sample"]=dict(Counter(data.prior_sources.values()))
        if "atlas_one_hot" in data.prior_sources.values():
            print("WARNING: one-hot atlas used, assignment may be effectively fixed with beta=1 and tau=0.5")
    (a.out/"run.json").write_text(json.dumps(status,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(status["status"],a.out)


if __name__=="__main__":
    main()
