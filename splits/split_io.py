"""CSV and provenance helpers. All input IDs are opaque strings."""
import csv
import hashlib
import json
from pathlib import Path

RULES = json.loads(Path(__file__).with_name("constraints.json").read_text(encoding="utf-8"))
FIELDS = ("sample_id", "group_id", "label", "official_split")
LONG = ("fold", "role", *FIELDS)


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def load(path, fields, *, permit_empty=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        require(len(header) == len(set(header)), f"{path}: duplicate column")
        require(set(fields) <= set(header), f"{path}: required columns {fields}")
        result = []
        for row in reader:
            loc = f"{path}, line {reader.line_num}"
            require(None not in row and None not in row.values(), f"{loc}: wrong column count")
            for col in set(row) & {"sample_id", "group_id", "visit_id"}:
                value = row[col]
                require(value == value.strip() and value.isprintable(), f"{loc}: invalid {col}")
                if col != "group_id":
                    require(value, f"{loc}: empty {col}")
            result.append(row)
    require(result or permit_empty, f"{path}: no data rows")
    return result


def index(rows, fields=("sample_id",)):
    by_key = {}
    for line, row in enumerate(rows, start=2):
        key = tuple(row[c] for c in fields)
        require(key not in by_key, f"duplicate key {fields} on data row {line}")
        by_key[key] = row
    return {k[0]: v for k, v in by_key.items()} if len(fields) == 1 else by_key


def save(path, fields, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report(path, payload, inputs, outputs):
    files = {"input_sha256": {k: digest(p) for k, p in inputs.items() if p},
             "output_sha256": {name: digest(path / name) for name in outputs},
             "constraints_sha256": digest(Path(__file__).with_name("constraints.json"))}
    with (path / "report.json").open("x", encoding="utf-8") as stream:
        json.dump({**payload, **files}, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


def check_counts(observed, expected, allow):
    warnings = [f"{key}: observed {observed.get(key, 0)}, configured target {target}"
                for key, target in expected.items() if observed.get(key, 0) != target]
    require(allow or not warnings, "cohort counts differ: " + " | ".join(warnings)
            + ". Check sources first. --allow-count-mismatch is for exploratory runs only.")
    return warnings
