"""Input checks shared by the point cloud and clinical pipelines."""
import csv
from pathlib import Path


def rows(path, required):
    """Parse a well-formed CSV and preserve IDs, including leading zeros."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if len(set(cols)) != len(cols) or not set(required) <= set(cols):
            raise ValueError(f"{path}: require unique headers including {list(required)}")
        for i, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"{path} row {i}: inconsistent number of cells")
            yield {k: v.strip() for k, v in row.items()}


def unique_rows(path, fields):
    result = {}
    for row in rows(path, ("sample_id", *fields)):
        key = row["sample_id"]
        if not key or key in result:
            raise ValueError(f"{path}: missing or duplicate sample_id: {key!r}")
        result[key] = {f: row[f] for f in fields}
    return result


def fold_roles(path, fold, task):
    """Additional checks for one fold. Verify all folds using splits/partitions.py."""
    roles, group_roles = {}, {}
    if not 1 <= fold <= (1 if task == "scanobjectnn" else 5):
        raise ValueError("fold outside task range")
    for r in rows(path, ("fold", "role", "sample_id", "group_id", "official_split")):
        if int(r["fold"]) != fold:
            continue
        sid, group, role = r["sample_id"], r["group_id"], r["role"]
        if not sid or sid in roles or role not in {"train", "val", "test"}:
            raise ValueError(f"fold {fold}: invalid role or missing/duplicate ID: {sid!r}")
        if group and group_roles.setdefault(group, role) != role:
            raise ValueError(f"{sid}: group spans multiple roles")
        if task.startswith("ideas") and sid != group:
            raise ValueError(f"{sid}: IDEAS subject ID and group ID must match")
        if task == "scanobjectnn":
            required = "test" if role == "test" else "train"
            if r["official_split"] != required:
                raise ValueError(f"{sid}: official split mismatch")
        else:
            if not group:
                raise ValueError(f"{sid}: missing source group")
            if r["official_split"]:
                raise ValueError(f"{sid}: unexpected official_split for a medical task")
        roles[sid] = role
    if set(roles.values()) != {"train", "val", "test"}:
        raise ValueError(f"fold {fold} must contain train, val and test")
    return roles
