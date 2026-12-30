"""Recover role evidence from prediction CSVs, without inferring membership from scores."""
import argparse
import csv
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .partitions import SCAN, TASKS, execute, read_manifest
    from .split_io import FIELDS, RULES, load, report, require, save
else:
    from partitions import SCAN, TASKS, execute, read_manifest
    from split_io import FIELDS, RULES, load, report, require, save

MODES = {"full": {"train", "val", "test"}, "val-test": {"val", "test"},
         "test-only": {"test"}, "scan-val": {"val"}}
LOG_FIELDS = ("fold", "role", "sample_id")


def merge(logs, data, task, mode, separate_files):
    streams = defaultdict(dict)
    sources, inputs = [], {}
    fold_ids = {str(f) for f in range(1, RULES[task]["folds"] + 1)}
    require(len(logs) > 0, "supply one or more prediction CSVs")
    for i, path in enumerate(logs, 1):
        source = f"log_{i:03d}"
        inputs[source] = path
        records = load(path, LOG_FIELDS)
        counter = Counter()
        for line, row in enumerate(records, 2):
            loc = f"{source}, row {line}"
            sid, f, role = row["sample_id"], row["fold"], row["role"]
            require(sid in data, f"{loc}: sample outside the eligible manifest")
            require(f in fold_ids, f"{loc}: invalid fold for task")
            require(role in MODES[mode], f"{loc}: role outside requested mode {mode}")
            require(row.get("task", task) == task, f"{loc}: task mismatch")
            for name in FIELDS[1:]:
                if name in row:
                    require(row[name] == data[sid][name], f"{loc}: {name} conflicts with manifest")
            for name in ("method", "seed"):
                if name in row:
                    require(row[name] and row[name] == row[name].strip() and row[name].isprintable(),
                            f"{loc}: {name} must be nonempty when its column is supplied")
            key = (source if separate_files else None, row.get("method"), row.get("seed"))
            run = streams[key]
            pair = (int(f), sid)
            require(pair not in run or run[pair] == role, f"{loc}: conflicting roles within run")
            require(pair not in run, f"{loc}: duplicate assignment within run. "
                    "Supply method/seed or use --separate-files for independent complete logs.")
            run[pair] = role
            counter[role] += 1
        sources.append({"source": source, "rows": len(records), "roles": dict(counter)})
    baseline = next(iter(streams.values()))
    runs = []
    for key, current in streams.items():
        require(all(baseline[k] == current[k] for k in current.keys() & baseline.keys()),
                "conflicting assignments across runs")
        require(current.keys() == baseline.keys(), "different assignment coverage across runs")
        runs.append(dict(zip(("file_scope", "method", "seed", "rows"), [*key, len(current)])))
    return baseline, runs, sources, inputs


def check_coverage(task, data, mode, roles, expected):
    folds = list(range(1, RULES[task]["folds"] + 1))
    tests = {f: set() for f in folds}
    vals = {f: set() for f in folds}
    for (f, sid), role in roles.items():
        if role == "test":
            tests[f].add(sid)
        if role == "val":
            vals[f].add(sid)
    for f in folds:
        require({r for (j, _), r in roles.items() if j == f} == MODES[mode],
                f"fold {f} missing a role required by mode {mode}")
    if mode == "full":
        require(len(roles) == len(folds) * len(data), "incomplete full assignment coverage")
    if "test" in MODES[mode]:
        if task == SCAN:
            require(tests[1] == {s for s, row in data.items() if row["official_split"] == "test"},
                    "missing or changed official test rows")
        else:
            require(Counter(s for ids in tests.values() for s in ids) == Counter(data.keys()),
                    "every eligible sample must appear in test exactly once")
    if expected is not None:
        require("val" in MODES[mode] and list(expected) == [len(vals[f]) for f in folds],
                "--expected-val-counts must match logged validation sample counts by fold")
        return "provided_validation_counts"
    if mode in ("val-test", "scan-val"):
        require(task != SCAN, "Scan validation logs require independently sourced --expected-val-counts")
        require({frozenset(v) for v in vals.values()} == {frozenset(t) for t in tests.values()},
                "validation logs do not form intact rotating folds. Check missing rows first. "
                "For a documented different design supply independent --expected-val-counts.")
        return "validation_sets_form_a_permutation_of_test_folds"
    return "complete_roles" if mode == "full" else "complete_test_only"


def infer(*, task, mode, manifest, logs, out, expected_val_counts=None, separate_files=False,
          allow_count_mismatch=False, scan_samples_only=False):
    require(mode in MODES, "invalid mode")
    require(mode != "scan-val" or task == SCAN, "scan-val only applies to ScanObjectNN")
    require(mode != "test-only" or task != SCAN, "Scan test records cannot recover a validation list")
    require(not scan_samples_only or task == SCAN, "--scan-samples-only requires ScanObjectNN")
    data, _ = read_manifest(manifest, task, allow_count_mismatch, scan_samples_only)
    roles, runs, sources, inputs = merge(logs, data, task, mode, separate_files)
    validation_check = check_coverage(task, data, mode, roles, expected_val_counts)
    out = Path(out)
    require(not out.exists(), "output directory already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        base = Path(temp)
        partial = base / "intermediate.csv"
        if task == SCAN:
            backend, arg = "from-val", "val_ids"
            save(partial, ("sample_id",), (dict(sample_id=s) for (_, s), r in sorted(roles.items())
                                           if r == "val"))
        elif mode == "test-only":
            backend, arg = "from-oof", "test_folds"
            save(partial, ("sample_id", "fold"), (dict(fold=f, sample_id=s) for f, s in sorted(roles)))
        else:
            backend, arg = "verify", "assignments"
            save(partial, LOG_FIELDS, (dict(fold=f, sample_id=s, role=roles.get((f, s), "train"))
                                       for f in range(1, 6) for s in data))
        result = execute(backend, task, manifest, base / "verified", **{arg: partial},
                         allow_count_mismatch=allow_count_mismatch, scan_samples_only=scan_samples_only)
        verified = base / "verified" / "assignments.csv"
        evidence = []
        for row in load(verified, LOG_FIELDS):
            k = (int(row["fold"]), row["sample_id"])
            if k in roles:
                require(roles[k] == row["role"], "supplied role inconsistent with verified results")
                origin = "observed_in_log"
            elif task == SCAN and row["role"] == "test":
                origin = "official_test_from_manifest"
            elif mode == "test-only":
                origin = "new_validation_rotation" if row["role"] == "val" else "train_after_new_rotation"
            else:
                require(row["role"] == "train", "unexplained missing evidence")
                origin = "train_by_complement"
            evidence.append({**row, "origin": origin})
        status = {"full": "logged_full_roles",
                  "val-test": "logged_validation_test_train_by_complement",
                  "test-only": "logged_test_only_new_validation_and_train_roles",
                  "scan-val": "logged_validation_manifest_test_train_by_complement"}[mode]
        result.update(status=status, mode="from-logs", log_mode=mode, validation_check=validation_check,
                      expected_val_counts=expected_val_counts, backend=backend, sources=sources,
                      separate_files=separate_files, runs=runs, distinct_observed_roles=len(roles),
                      role_evidence_counts=dict(Counter(r["origin"] for r in evidence)))
        expected_seeds = set(map(str, RULES["training_seeds_unchanged_splits"]))
        if any(r["seed"] is not None and r["seed"] not in expected_seeds for r in runs):
            result["warnings"].append("One or more supplied seeds differ from the configured training seeds.")
        if mode != "full":
            result["warnings"].append("Some assignments are filled by rule. See role_evidence.csv for row origins.")
        out.mkdir(exist_ok=False)
        shutil.copyfile(verified, out / "assignments.csv")
        save(out / "role_evidence.csv", (*LOG_FIELDS, "origin"), evidence)
        report(out, result, {"manifest": manifest, **inputs}, ["assignments.csv", "role_evidence.csv"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--logs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expected-val-counts", nargs="+", type=int,
                   help="independent validation sample counts in outer fold order")
    p.add_argument("--separate-files", action="store_true", help="each file contains complete runs")
    p.add_argument("--allow-count-mismatch", action="store_true", help="exploratory runs only")
    p.add_argument("--scan-samples-only", action="store_true")
    args = p.parse_args()
    try:
        summary = infer(**vars(args))
        for msg in summary["warnings"]:
            print("WARNING:", msg)
        print(summary["status"], args.out)
    except (OSError, ValueError, csv.Error) as exc:
        p.error(str(exc))
