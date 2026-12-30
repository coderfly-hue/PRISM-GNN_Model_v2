"""Build the experiment matrix, including sampling controls and GP comparisons.
Every row is written from configs/protocol.json, configs/experiments.json and baselines/registry.json.
"""
import argparse
import csv
import json
from math import cos, pi
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def lr_at(epoch, cfg):
    peak, low = cfg["learning_rate"], cfg["minimum_learning_rate"]
    warm, last = cfg["linear_warmup_epochs"], cfg["max_epochs"]
    if not 1 <= epoch <= last:
        raise ValueError("epoch outside schedule")
    if epoch <= warm:
        return peak * epoch / warm
    return low + (peak - low) * (1 + cos(pi * (epoch - warm) / (last - warm))) / 2


def grid(p, methods):
    for task, spec in p["tasks"].items():
        for method in spec["allowed_prism"]:
            if method == "prism_m":
                for setting in ["pre", "full"]:
                    yield task, method, setting, spec["sampling"]
            else:
                yield task, method, ("geometry" if method == "prism_g" else "prior"), spec["sampling"]
        for method, item in methods.items():
            if task in item["tasks"]:
                for setting in item["settings"]:
                    yield task, method, setting, ("none" if item["kind"] == "clinical" else spec["sampling"])
        if task == "ideas_outcome":
            for sampling in p["preprocessing"]["ideas"]["sampling_ablations"]:
                for method in ["prism_g", "gspoint"]:
                    yield task, method, "geometry", sampling


def build():
    p = read("configs/protocol.json")
    new = read("configs/implementation_defaults.json")["defaults"]
    methods = read("baselines/registry.json")["methods"]
    out = {}
    for task, method, setting, sampling in grid(p, methods):
        tag = "__".join([task, method, setting, sampling])
        spec = p["tasks"][task]
        kind = methods[method]["kind"] if method in methods else "prism"
        uses_prior = kind == "late_fusion" or method in ("prism_m","prism_gp")
        uses_points = kind != "clinical"
        model = {}
        choices = {}
        if kind == "prism":
            model.update(p["prism"]["shared"])
            model.update(p["prism"]["prior_assisted" if uses_prior else "geometry"])
            if not uses_prior:
                choices.update(alpha_geo=new["G_alpha_geo"],alpha_feat=new["G_alpha_feat"])
        else:
            model.update(methods[method]["specified"])
            if kind == "late_fusion":
                base = methods[method]["backbone"]
                choices.update(reuse_backbone=base, backbone_config=methods[base]["specified"])
        c = dict(status="experiment_configuration",task=task,method=method,kind=kind,
                 setting=setting,sampling=sampling,n_classes=spec["n_classes"],folds=spec["n_folds"],
                 seeds=p["seeds"],n_points=spec["n_points"] if uses_points else 0,
                 raw_channels=spec["input"] if uses_points else [],external_atlas=uses_prior,
                 clinical=p["clinical"].get(setting,[]),model_settings=model,
                 implementation_options=choices,
                 requires_verified_assignments=True)
        if method=="clinical_xgboost":
            choices["colsample_bytree"]=model["column_sampling_ratio"]
            c["training"]="tree parameters in model_settings; no neural optimizer"
        else:
            med = task!="scanobjectnn"
            c["training"]={**p["neural"],"batch_size":spec["batch_size"],"select":spec["select"],
                "train_augmentation":p["training_augmentation"][spec["augmentation"]] if uses_points else None,
                "train_sampler":"class_balanced" if task=="intra" else "shuffle",
                "loss":"class-balanced focal" if med else "cross_entropy",
                "gamma":spec["prism_gamma"] if kind=="prism" or not med else new["medical_neural_baseline_gamma"],
                "class_weights":"training_counts" if med else "ones"}
            if med and kind!="prism":
                choices["gamma_for_shared_loss"]=new["medical_neural_baseline_gamma"]
            choices["neural_defaults"]="See implementation_defaults.json for AdamW, warmup, clipping order, early stopping, sampler and loss conventions"
        if tag in out:
            raise RuntimeError(tag)
        out[tag] = c
    return out


def export(folder):
    exps = build()
    assert len(exps) == 69
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"experiments.json").write_text(json.dumps(exps,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (folder/"run_plan.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["experiment","task","method","setting","sampling","fold","seed","status"])
        for key,c in exps.items():
            for fold in range(1,c["folds"]+1):
                for seed in c["seeds"]:
                    w.writerow([key,c["task"],c["method"],c["setting"],c["sampling"],fold,seed,"planned"])
    with (folder/"learning_rates.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["epoch","learning_rate"])
        cfg=read("configs/protocol.json")["neural"]
        for e in range(1,cfg["max_epochs"]+1):
            w.writerow([e,format(lr_at(e,cfg),".12g")])
    print(f"{len(exps)} configurations, {sum(c['folds']*len(c['seeds']) for c in exps.values())} scheduled runs")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    export(args.out)
