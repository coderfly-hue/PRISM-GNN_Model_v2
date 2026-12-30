"""Fit and encode IDEAS clinical variables separately for each outcome prediction fold."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, pstdev

if __package__:
    from .common import unique_rows, fold_roles
else:
    from common import unique_rows, fold_roles

FIELDS = {
    "pre": ("duration_pre", "age_pre", "age_onset", "freq_pre", "lesion_side", "sex"),
    "full": ("duration_full", "age_surgery", "surgery_location", "pathology_group",
             "age_onset", "freq_full", "lesion_side", "sex"),
}
CATEGORICAL = {"surgery_location", "pathology_group", "lesion_side", "sex"}


def numeric(value, field):
    try:
        val = float(value)
    except ValueError as e:
        raise ValueError(f"{field}: expected a number or blank cell") from e
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"{field}: expected a finite non-negative value")
    return val


def fit(train_rows, setting, frequency_type="continuous"):
    """Only training records enter this function. Empty fields represent missing values."""
    fields = FIELDS[setting]
    fitted = {}
    for col in fields:
        observed = [r[col] for r in train_rows if r[col] != ""]
        if not observed:
            raise ValueError(f"{col}: entirely missing in training fold. Review source or protocol.")
        if col in CATEGORICAL or (col.startswith("freq_") and frequency_type == "categorical"):
            fitted[col] = {"kind": "categorical", "n_observed": len(observed),
                           "vocabulary": {x: i for i, x in enumerate(sorted(set(observed)), 2)},
                           "missing_id": 0, "unknown_id": 1}
        else:
            values = [numeric(x, col) for x in observed]
            sd = pstdev(values)
            fitted[col] = {"kind": "continuous", "n_observed": len(values),
                           "mean": fmean(values), "std_ddof0": sd, "scale": sd or 1.0}
    return {"status": "fitted", "setting": setting, "fields": list(fields),
            "n_train": len(train_rows), "parameters": fitted}


def encode(record, fitted):
    """Return model-ready values and observation flags (1 = observed), without targets."""
    out = {}
    for col in fitted["fields"]:
        spec, raw = fitted["parameters"][col], record[col]
        out[col + "__observed"] = int(raw != "")
        if raw == "":
            out[col] = 0
        elif spec["kind"] == "categorical":
            out[col] = spec["vocabulary"].get(raw, spec["unknown_id"])
        else:
            out[col] = (numeric(raw, col) - spec["mean"]) / spec["scale"]
            if not math.isfinite(out[col]):
                raise ValueError(f"{col}: nonfinite standardized value")
    return out


def prepare(data, assignments, fold, setting, out, frequency_type="continuous"):
    roles = fold_roles(assignments, fold, "ideas_outcome")
    records = unique_rows(data, FIELDS[setting])
    missing = roles.keys() - records.keys()
    if missing:
        raise ValueError(f"{len(missing)} assigned sample IDs absent from clinical table")
    fitted = fit([records[s] for s in roles if roles[s] == "train"], setting, frequency_type)
    fitted["fold"] = fold
    encoded = [{"sample_id": s, "role": role, **encode(records[s], fitted)}
               for s, role in roles.items()]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "fitted.json").write_text(
        json.dumps(fitted, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    cols = fitted["fields"]
    with (out / "encoded.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "role", *cols,
                                              *(col + "__observed" for col in cols)])
        writer.writeheader()
        writer.writerows(encoded)
    print(f"{setting}, fold {fold}: {len(encoded)} encoded, "
          f"{len(records)-len(encoded)} unassigned rows ignored, "
          f"{fitted['n_train']} training rows fitted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--assignments", type=Path, required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--setting", choices=FIELDS, required=True)
    p.add_argument("--frequency-type", choices=["continuous", "categorical"], default="continuous")
    p.add_argument("--out", type=Path, required=True)
    prepare(**vars(p.parse_args()))
