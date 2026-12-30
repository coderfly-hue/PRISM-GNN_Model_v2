"""Preprocess individual point clouds from NPZ files. See README.md for input formats."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

if __package__:
    from . import geometry as geo
    from .common import fold_roles, rows, unique_rows
else:
    import geometry as geo
    from common import fold_roles, rows, unique_rows

TASKS = ("ideas_outcome", "ideas_patient_control", "intra", "scanobjectnn")
K = 32


def stream(*parts):
    """Independent deterministic streams for sampling and training augmentation."""
    key = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "little"))


def read_map(path):
    mapping = {}
    for r in rows(path, ("hemisphere", "region", "target")):
        pair = (r["hemisphere"], r["region"])
        target = int(r["target"])
        if (pair[0] not in ("left", "right") or not pair[1] or pair in mapping
                or not 0 <= target < K):
            raise ValueError(f"Invalid or duplicate atlas mapping {pair} -> {target}")
        mapping[pair] = target
    if set(mapping.values()) != set(range(K)):
        raise ValueError("Atlas targets must cover 0..31")
    return mapping


def check_axis(data, key, size):
    """An optional order declaration must match the original positional axis."""
    if key in data:
        order = np.asarray(data[key])
        if order.dtype.kind not in "iu" or not np.array_equal(order, np.arange(size)):
            raise ValueError(f"{key}: expected ordered integer IDs 0..{size-1}. "
                             "Align the source arrays explicitly before preprocessing.")


def prior_metadata(data, mapping):
    """Do not even load an unused atlas confidence array for a G experiment."""
    if mapping is None:
        return {"prior_source": "none"}
    targets = list(mapping.values())
    if (any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
            for i in targets) or set(targets) != set(range(K))):
        raise ValueError("Atlas map must use all and only integer targets 0..31")
    keys = set(data.keys())
    present = keys.intersection({"left_prior", "right_prior"})
    if len(present) == 1:
        raise ValueError("Provide both left_prior and right_prior or neither")
    if not present:
        if keys.intersection({"prior_targets", "left_prior_index", "right_prior_index"}):
            raise ValueError("Prior axis metadata supplied without confidence matrices")
        return {"prior_source": "atlas_one_hot", "prior_target_order": "atlas_map"}
    check_axis(data, "prior_targets", K)
    return {"prior_source": "provided_confidence",
            "prior_target_order": "explicit_0_to_31" if "prior_targets" in keys else "positional_0_to_31",
            "prior_vertex_order": {s: "explicit_0_based" if s + "_prior_index" in keys else "positional"
                                   for s in ("left", "right")}}


def sampled_confidence(data, side, size, idx):
    """Gather the unnormalized confidences in exactly the FPS vertex order."""
    key = side + "_prior"
    check_axis(data, key + "_index", size)
    conf = np.asarray(data[key])
    if conf.shape != (size, K) or conf.dtype.kind not in "iuf":
        raise ValueError(f"{key}: expected a numeric {size}×{K} matrix in atlas target order")
    if not np.isfinite(conf).all() or np.any(conf < 0) or np.any(conf > 1):
        raise ValueError(f"{key}: confidences must be finite and within [0,1]")
    if not np.all(conf.any(axis=1)):
        raise ValueError(f"{key}: every vertex must have at least one positive confidence")
    return conf[idx]


def sample_ideas(data, method, rng, mapping):
    if mapping is not None and method != "stratified":
        raise ValueError("Only stratified IDEAS sampling supports anatomical priors")
    info = prior_metadata(data, mapping)
    coords, supplied, indices, priors = [], [], [], []
    for side in ("left", "right"):
        xyz = geo.cloud(data, f"{side}_xyz")
        n = geo.normals(data, len(xyz), f"{side}_normals")
        labels = None
        if method == "stratified":
            lab = data[f"{side}_region"]
            if lab.shape != (len(xyz),) or lab.dtype.kind not in "iuU":
                raise ValueError(f"{side}_region: expected one integer or string per vertex")
            labels = np.char.strip(lab.astype(str))
            if np.any(labels == ""):
                raise ValueError(f"{side}_region: empty region")
        idx = geo.sample_hemi(xyz, method, rng, labels)
        coords.append(xyz[idx])
        indices.append(idx)
        supplied.append(n[idx] if n is not None else np.zeros((len(idx), 3)))
        if mapping is not None:
            missing = [str(lab) for lab in np.unique(labels) if (side, str(lab)) not in mapping]
            if missing:
                raise ValueError(f"Unmapped {side} atlas label(s): {missing[:5]}")
            if info["prior_source"] == "provided_confidence":
                priors.append(sampled_confidence(data, side, len(xyz), idx))
            else:
                priors.append(np.eye(K)[[mapping[side, lab] for lab in labels[idx]]])
    return (np.concatenate(coords), np.concatenate(indices), np.concatenate(supplied),
            np.concatenate(priors) if mapping is not None else None)


def process(data, *, task, role, sample_id, sampling=None, sample_seed=2026, seed=None,
            epoch=1, sigma_p=None, vertical="y", mapping=None, region_prior=None):
    """Return arrays for one sample. Only features is a shared raw network input."""
    if task not in TASKS or role not in ("train", "val", "test") or not sample_id:
        raise ValueError("Invalid task, role or sample ID")
    train, ideas, scan = role == "train", task.startswith("ideas_"), task == "scanobjectnn"
    if train and (seed is None or epoch < 1):
        raise ValueError("Training requires an explicit --seed and a positive --epoch")
    if sampling is None:
        sampling = "stratified" if ideas else ("official" if scan else "fps")
    if (not ideas and sampling != ("official" if scan else "fps")) or (ideas and sampling == "official"):
        raise ValueError("Sampling method incompatible with the task")
    if mapping is not None and (task != "ideas_outcome" or sampling != "stratified"):
        raise ValueError("Atlas maps are only accepted for IDEAS stratified outcome prediction")
    if region_prior is not None and (mapping is None or region_prior.shape != (K, K)
                                     or not np.isfinite(region_prior).all()):
        raise ValueError("A finite 32×32 region prior requires a corresponding atlas map")
    sample_rng = stream("sampling", sample_seed, sample_id)
    train_rng = stream("training", seed, epoch, sample_id) if train else None
    supplied = prior = None
    if ideas:
        pos, idx, supplied, prior = sample_ideas(data, sampling, sample_rng, mapping)
    elif scan:
        pos = geo.cloud(data)
        if len(pos) != 1024:
            raise ValueError("Expected 1,024-point PB_T50_RS input. "
                             "Check the release and original sampling rule before converting.")
        idx = np.arange(1024)
    else:
        raw = geo.cloud(data)
        source_n = geo.normals(data, len(raw))
        if len(raw) >= 2048:
            idx = geo.fps(raw, 2048, sample_rng)
        elif train:
            idx = np.r_[np.arange(len(raw)), train_rng.choice(len(raw), 2048-len(raw), replace=True)]
        else:
            idx = np.arange(2048) % len(raw)
        pos = raw[idx]
        supplied = None if source_n is None else source_n[idx]
    if len(np.unique(pos, axis=0)) <= 16:
        raise ValueError("Insufficient unique coordinates for 16-neighbor PCA")
    x, center, divisor = geo.normalize(pos)
    keep = np.arange(len(x))
    if train:
        x, rot, ratio = geo.augment(x, train_rng, scan, vertical)
        if task == "intra" and len(raw) < len(idx):
            # Retain one jitter realization per source vertex in a short segment.
            # All repeated rows then receive the same frame and descriptors.
            x = x[idx]
        if supplied is not None:
            supplied = supplied @ rot.T
        keep = geo.replacement_indices(len(x), ratio, train_rng, ideas)
    n, curvature, frames = geo.local_pca_frames(x, sigma_p, supplied=supplied)
    x, n, curvature = x[keep], n[keep], curvature[keep]
    features = x if scan else np.column_stack((x, n, curvature))
    out = {"features": features, "frames": frames[keep], "source_index": idx[keep], "center": center,
           "normalization_divisor": np.asarray(divisor), "dropout_replaced": keep != np.arange(len(x))}
    if scan:
        # Optional cache for PRISM's internal frame only; never a shared raw input.
        out["internal_pca"] = np.column_stack((n, curvature))
    if prior is not None:
        prior = prior[keep]
        mass = prior.sum(axis=0, dtype=np.float64)
        if not np.all(mass > 0):
            raise ValueError("Some atlas targets are absent in this sample. Check the mapping / QC.")
        out["prior"] = prior
        out["anchors"] = (prior.T @ x) / mass[:, None]
        if region_prior is not None:
            out["region_prior"] = region_prior
    else:
        out["anchors"] = x[geo.fps(x, K, stream("anchor", sample_seed, sample_id))]
        if not ideas:
            distances = cdist(x, out["anchors"])
            weights = 1 / (distances + geo.EPS)
            out["initial_assignment"] = weights / weights.sum(axis=1, keepdims=True)
    metadata = {"status": "processed", "task": task, "role": role,
                **prior_metadata(data, mapping), "frames_source": "shared_pre_dropout_pca",
                "sample_id": sample_id, "sampling": sampling, "sample_seed": sample_seed,
                "seed": seed if train else None, "epoch": epoch if train else None,
                "sigma_p": sigma_p if sigma_p is not None else "distance_to_16th_neighbor",
                "atlas_map": mapping is not None, "region_prior": region_prior is not None,
                "vertical": vertical if scan else None}
    out["metadata"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
    for field, value in out.items():
        if value.dtype.kind == "f":
            if not np.isfinite(value).all():
                raise ValueError(f"{field}: non-finite values")
            if field == "prior" and metadata["prior_source"] == "provided_confidence":
                # No clipping, smoothing, row normalization, or in-place conversion.
                continue
            if field not in {"center", "normalization_divisor"}:
                out[field] = value.astype(np.float32)
    return out


def write_sample(source, destination, **settings):
    if destination.suffix != ".npz":
        raise ValueError("Use an .npz extension for each point-cloud output")
    with np.load(source, allow_pickle=False) as data:
        output = process(data, **settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream_out:
        np.savez_compressed(stream_out, **output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="one NPZ file")
    group.add_argument("--index", type=Path, help="CSV sample_id,path for batch mode")
    p.add_argument("--output", type=Path, required=True, help="new NPZ file or batch directory")
    p.add_argument("--role", choices=("train", "val", "test"), help="single NPZ only")
    p.add_argument("--sample-id", help="single NPZ only; defaults to input stem")
    p.add_argument("--assignments", type=Path, help="validated assignments.csv for batch mode")
    p.add_argument("--fold", type=int, help="batch mode; starts at 1")
    p.add_argument("--sampling", choices=("stratified", "fps", "uniform", "official"))
    p.add_argument("--sample-seed", type=int, default=2026)
    p.add_argument("--seed", type=int, help="training seed; required for training")
    p.add_argument("--epoch", type=int, default=1)
    p.add_argument("--sigma-p", type=float, help="fixed Gaussian bandwidth instead of 16-NN radius")
    p.add_argument("--vertical", choices=("x", "y", "z"), default="y")
    p.add_argument("--atlas-map", type=Path, help="only for IDEAS GP/M and atlas-assisted baselines")
    p.add_argument("--region-prior", type=Path, help="optional external 32×32 NPY in atlas target order")
    a = p.parse_args()
    settings = dict(task=a.task, sampling=a.sampling, sample_seed=a.sample_seed, seed=a.seed,
                    epoch=a.epoch, sigma_p=a.sigma_p, vertical=a.vertical,
                    mapping=read_map(a.atlas_map) if a.atlas_map else None,
                    region_prior=np.load(a.region_prior, allow_pickle=False) if a.region_prior else None)
    if a.input:
        if a.assignments or a.fold is not None or not a.role:
            p.error("Use --input with --role, without --assignments or --fold")
        write_sample(a.input, a.output, role=a.role, sample_id=a.sample_id or a.input.stem, **settings)
        return
    if a.role or a.sample_id or not a.assignments or a.fold is None or a.seed is None:
        p.error("Use --index with --assignments, --fold and --seed, without --role or --sample-id")
    roles = fold_roles(a.assignments, a.fold, a.task)
    index = unique_rows(a.index, ["path"])
    if roles.keys() - index.keys():
        raise ValueError("Missing assigned sample ID(s) from point index")
    sources = {sid: (a.index.parent / index[sid]["path"]).resolve() for sid in roles}
    if len(set(sources.values())) != len(sources) or not all(s.is_file() for s in sources.values()):
        raise ValueError("Check for missing or reused input NPZ paths")
    a.output.mkdir(parents=True, exist_ok=False)
    generated = []
    for i, (sid, role) in enumerate(roles.items(), 1):
        name = f"{i:06}.npz"
        write_sample(sources[sid], a.output / name, role=role, sample_id=sid, **settings)
        generated.append((sid, role, name))
    with (a.output / "index.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("sample_id", "role", "path"))
        writer.writerows(generated)
    print(f"{len(generated)} files written for fold {a.fold}, seed {a.seed}, epoch {a.epoch}")


if __name__ == "__main__":
    main()
