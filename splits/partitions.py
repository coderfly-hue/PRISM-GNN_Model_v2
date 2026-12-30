"""Validate, import or create PRISM-GNN dataset partitions."""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

if __package__:
    from .split_io import RULES, FIELDS, LONG, check_counts, load, index, require, save, report
else:
    from split_io import RULES, FIELDS, LONG, check_counts, load, index, require, save, report

SCAN = "scanobjectnn"
PRIMARY = "ideas_outcome"
TASKS = (PRIMARY, "ideas_patient_control", "intra", SCAN)
ROLES = ("train", "val", "test")


def read_manifest(path, task, allow, sample_only):
    rows = index(load(path, FIELDS))
    ids = sorted(rows)
    groups = {}
    expected_labels = set(map(str, range(15 if task == SCAN else 2)))
    notices = []
    for sid in ids:
        row = rows[sid]
        group, label, official = (row[k] for k in FIELDS[1:])
        require(label in expected_labels, "invalid class code")
        require(group or sample_only, "group_id missing")
        if task.startswith("ideas"):
            require(sid == group, "IDEAS requires sample_id = group_id, one row per subject")
        if task != SCAN:
            require(not official, "official_split only applies to ScanObjectNN")
        else:
            require(official in {"train", "test"}, "ScanObjectNN needs official train/test tags")
            require(not sample_only or not group, "--scan-samples-only requires all group_id cells empty")
            if group:
                pair = (label, official)
                require(groups.setdefault(group, pair) == pair,
                        "ScanObjectNN instance spans different labels or official partitions. "
                        "Check source IDs. Do not change official roles.")
    counts = Counter(rows[s]["label"] for s in ids)
    require(set(counts) == expected_labels, "manifest omits one or more classes")
    if task != SCAN:
        notices = check_counts(counts, RULES[task]["labels"], allow)
        if task == "intra":
            n = len({row["group_id"] for row in rows.values()})
            if n != RULES[task]["released_source_models"]:
                notices.append(f"IntrA has {n} represented groups. Check mapping against 103 released models.")
    elif sample_only:
        notices.append("No instance IDs: only sample-level validation. Cannot check instance overlap "
                       "or perform instance-level bootstrap.")
    return {sid: rows[sid] for sid in ids}, notices


def rotate(membership):
    """Use a fixed next-fold validation rule only for newly assigned validation roles."""
    return {(test, sid): ("test" if fold == test else "val" if fold == test % 5 + 1 else "train")
            for test in range(1, 6) for sid, fold in membership.items()}


def scan_roles(data, val_ids):
    train = {s for s, r in data.items() if r["official_split"] == "train"}
    require(val_ids <= train, "Scan validation must be a subset of official train")
    return {(1, s): ("test" if s not in train else "val" if s in val_ids else "train") for s in data}


def regenerate(data, task, seed, fraction):
    ids = list(data)
    y = [row["label"] for row in data.values()]
    if task == SCAN:
        # Split whole instances when available; specify the validation fraction.
        units = {row["group_id"] or s: row["label"] for s, row in data.items()
                 if row["official_split"] == "train"}
        keys = sorted(units)
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        _, val = next(splitter.split(keys, [units[k] for k in keys]))
        held = {keys[i] for i in val}
        return scan_roles(data, {s for s, row in data.items() if (row["group_id"] or s) in held})
    if task == "intra":
        groups = [row["group_id"] for row in data.values()]
        require(len(set(groups)) >= 5, "need at least 5 complete vascular models")
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(ids, y, groups)
    else:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(ids, y)
    membership = {ids[i]: f for f, (_, test_idx) in enumerate(folds, 1) for i in test_idx}
    return rotate(membership)


def read_roles(path, data):
    records = load(path, ("fold", "role", "sample_id"))
    index(records, ("fold", "sample_id"))
    roles = {}
    for row in records:
        sid = row["sample_id"]
        require(sid in data, "assignment contains ID outside manifest")
        for k in FIELDS[1:]:
            if k in row:
                require(row[k] == data[sid][k], f"{k} disagrees with manifest")
        require(row["fold"] in {"1", "2", "3", "4", "5"}, "invalid fold")
        roles[int(row["fold"]), sid] = row["role"]
    return roles


def validate(data, task, roles, notices):
    folds = list(range(1, RULES[task]["folds"] + 1))
    require(set(roles) == {(f, s) for s in data for f in folds},
            "need exactly one assignment per sample per outer fold")
    labels = sorted({r["label"] for r in data.values()}, key=int)
    audit, tested, validation = [], {}, {}
    for f in folds:
        group_roles = {}
        for s, row in data.items():
            role = roles[f, s]
            require(role in ROLES, "expected train, val or test")
            unit = row["group_id"] or s
            require(group_roles.setdefault(unit, role) == role, f"fold {f}: group leakage")
            if task == SCAN:
                require((role == "test") == (row["official_split"] == "test"),
                        "ScanObjectNN official test partition was changed")
            elif role == "test":
                require(s not in tested, "duplicate outer test membership")
                tested[s] = f
        detail = {}
        for role in ROLES:
            subset = [r for s, r in data.items() if roles[f, s] == role]
            counts = Counter(r["label"] for r in subset)
            require(set(counts) == set(labels), f"fold {f}: {role} lacks one or more classes")
            group_count = len({r["group_id"] for r in subset}) if subset[0]["group_id"] else None
            detail[role] = {"samples": len(subset), "groups": group_count,
                            "label_counts": dict(counts)}
            if role == "train":
                detail[role]["classification_weights"] = {
                    c: (1.0 if task == SCAN else len(subset) / (len(labels) * counts[c])) for c in labels
                }
        audit.append({"fold": f, **detail})
    if task != SCAN:
        require(set(tested) == set(data), "each eligible sample must be tested exactly once")
        for f in folds:
            v = {s for s in data if roles[f, s] == "val"}
            matching = [j for j in folds if v == {s for s in data if tested[s] == j}]
            validation[f] = matching[0] if matching else None
        if task == PRIMARY:
            require(set(validation.values()) == set(folds),
                    "IDEAS outcome requires 3:1:1 intact rotating validation and test folds")
        if task.startswith("ideas"):
            for c in labels:
                sizes = [row["test"]["label_counts"][c] for row in audit]
                if max(sizes) - min(sizes) > 1:
                    notices.append(f"Check uneven test counts for class {c}: {sizes}")
    else:
        validation[1] = "subset of official train"
    return audit, validation


def execute(mode, task, manifest, out, *, seed=None, val_fraction=None, assignments=None,
            test_folds=None, val_ids=None, allow_count_mismatch=False, scan_samples_only=False):
    require(not scan_samples_only or task == SCAN, "--scan-samples-only is for ScanObjectNN only")
    data, notices = read_manifest(manifest, task, allow_count_mismatch, scan_samples_only)
    sources = dict(manifest=manifest, assignments=assignments, test_folds=test_folds, val_ids=val_ids)
    procedure = None
    if mode == "rebuild":
        require(seed is not None and 0 <= seed < 2**32, "supply a nonnegative 32-bit split seed")
        if task == SCAN:
            require(val_fraction is not None and 0 < val_fraction < 1,
                    "specify --val-fraction in (0, 1) for ScanObjectNN")
            procedure = "StratifiedShuffleSplit on sorted official training " + (
                "samples" if scan_samples_only else "object instances")
        else:
            require(val_fraction is None, "--val-fraction applies to ScanObjectNN only")
            procedure = ("StratifiedGroupKFold" if task == "intra" else "StratifiedKFold")
            procedure += " on sorted sample IDs, shuffle=True, val=(test mod 5)+1"
        roles = regenerate(data, task, seed, val_fraction)
        provenance = "new_partition_created"
    elif mode == "verify":
        roles = read_roles(assignments, data)
        provenance = "imported_roles_consistency_checked"
    elif mode == "from-oof":
        require(task != SCAN, "OOF folds are not used on ScanObjectNN")
        original = index(load(test_folds, ("sample_id", "fold")))
        require(set(original) == set(data), "test-fold IDs do not match manifest")
        require({r["fold"] for r in original.values()} == {"1", "2", "3", "4", "5"},
                "test folds must be 1..5")
        roles = rotate({s: int(r["fold"]) for s, r in original.items()})
        provenance = "test_roles_imported_validation_training_assigned"
        procedure = "val=(test mod 5)+1"
    elif mode == "from-val":
        require(task == SCAN, "from-val applies to ScanObjectNN only")
        roles = scan_roles(data, set(index(load(val_ids, ("sample_id",)))))
        provenance = "official_roles_and_validation_ids_supplied"
    else:
        raise ValueError("unknown mode")
    audit, validation = validate(data, task, roles, notices)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "assignments.csv", LONG,
         (dict(fold=f, role=roles[f, s], **{k: data[s][k] for k in FIELDS})
          for f, s in sorted(roles)))
    payload = {
        "task": task, "mode": mode, "status": provenance, "warnings": notices,
        "procedure": procedure, "split_seed": seed, "validation_fraction_request": val_fraction,
        "training_seeds_fixed_partitions": RULES["training_seeds_unchanged_splits"],
        "validation_by_outer_fold": validation, "audit": audit,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__}
    }
    report(out, payload, sources, ["assignments.csv"])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("rebuild", "verify", "from-oof", "from-val"):
        command = commands.add_parser(name)
        command.add_argument("--task", choices=TASKS, required=True)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True, help="new directory only")
        command.add_argument("--allow-count-mismatch", action="store_true", help="exploratory runs only")
        command.add_argument("--scan-samples-only", action="store_true", help="all instance IDs unknown")
        if name == "rebuild":
            command.add_argument("--seed", required=True, type=int)
            command.add_argument("--val-fraction", type=float)
        else:
            field = {"verify": "assignments", "from-oof": "test-folds", "from-val": "val-ids"}[name]
            command.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    try:
        result = execute(**vars(args))
        for warning in result["warnings"]:
            print("WARNING:", warning)
        print(result["status"], args.out)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
