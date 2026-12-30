"""Check configuration coverage and record consistency. Does not train a model."""
from pathlib import Path
import argparse
import csv
import json

ROOT = Path(__file__).resolve().parent
TASKS = ["ideas_outcome", "ideas_patient_control", "intra", "scanobjectnn"]
SAMPLING = ["stratified", "stratified", "fps", "official"]
KEYS = "method task setting sampling".split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify():
    reg = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
    methods = reg["methods"]
    points, clinical, fusion = (
        {m for m, spec in methods.items() if spec["kind"] == k}
        for k in ("point", "clinical", "late_fusion")
    )
    check((len(points), len(clinical), len(fusion)) == (11, 2, 5), "method count")
    check({methods[m]["backbone"] for m in fusion} ==
          {"pointnext", "ptv3", "pointmamba", "gspoint", "eckconv"}, "fusion backbones")
    expected = {(m, task, "geometry", s) for m in points | {"prism_g"}
                for task, s in zip(TASKS, SAMPLING)}
    expected.update((m, TASKS[0], "geometry", s) for m in ("prism_g", "gspoint")
                    for s in ("fps", "uniform"))
    expected.update((m, TASKS[0], setting, "none" if m in clinical else "stratified")
                    for m in clinical | fusion | {"prism_m"} for setting in ("pre", "full"))
    expected.add(("prism_gp", TASKS[0], "prior", "stratified"))
    rows = load_csv(ROOT / "reference_metrics.csv")
    check(len(rows) == len(expected) == 69, "row count")
    check({tuple(row[k] for k in KEYS) for row in rows} == expected, "combination coverage")
    check(len(reg["prism_ablation"]) == 12 and len(reg["secondary_controls"]) == 3, "controls")
    version_rows = load_csv(ROOT / "versions.csv")
    check({row["method"] for row in version_rows} == set(methods), "version table")
    print("OK: 13 base methods, 5 late-fusion variants, 69 aggregate comparison rows, 12 fusion/ablation rows, 3 diagnostic controls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    verify()
