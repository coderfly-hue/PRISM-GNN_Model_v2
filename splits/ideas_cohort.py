"""Screen IDEAS subjects and export two task manifests from coded participant and follow-up tables."""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __package__:
    from .split_io import RULES, FIELDS, check_counts, load, index, require, save, report
else:
    from split_io import RULES, FIELDS, check_counts, load, index, require, save, report

COHORT = RULES["ideas_cohort"]
PATIENT = "ideas_patient_control"
OUTCOME = "ideas_outcome"


def build(subjects, followups, out, *, tie_choices=None, allow_count_mismatch=False):
    people = index(load(subjects, ("sample_id", "kind", "surface_qc")))
    visits = load(followups, ("sample_id", "visit_id", "months", "outcome"), permit_empty=True)
    index(visits, ("sample_id", "visit_id"))
    overrides = index(load(tie_choices, ("sample_id", "visit_id"))) if tie_choices else {}
    used = set()
    by_subject = defaultdict(list)
    for i, visit in enumerate(visits, 2):
        sid = visit["sample_id"]
        require(sid in people and people[sid]["kind"] == "patient",
                f"followups row {i}: missing patient link")
        require(visit["outcome"] in {"", "ambiguous", "0", "1"},
                f"followups row {i}: explicitly map outcome to 0, 1, blank or ambiguous")
        try:
            m = Decimal(visit["months"])
        except InvalidOperation as exc:
            raise ValueError(f"followups row {i}: missing or invalid month") from exc
        require(m.is_finite() and m >= 0, f"followups row {i}: invalid month")
        if COHORT["min_month"] <= m <= COHORT["max_month"]:
            by_subject[sid].append((abs(m - COHORT["target_month"]), visit))

    data = {OUTCOME: [], PATIENT: []}
    counts, audit, tied = Counter(), [], []
    for sid, subject in sorted(people.items()):
        kind, qc = subject["kind"], subject["surface_qc"]
        require(kind in {"patient", "control"}, "kind must be patient or control")
        require(qc in {"pass", "fail"}, "surface_qc must be pass or fail")
        counts[kind + "_total"] += 1
        detail = dict(sample_id=sid, kind=kind, surface_qc=qc, patient_control_label="",
                      outcome_status="control", visit_id="", months="", outcome_label="", tie_policy="")
        audit.append(detail)
        if qc == "fail":
            counts[kind + "_surface_qc_excluded"] += 1
            detail["outcome_status"] = "surface_qc_failed" if kind == "patient" else "control"
            continue

        group_label = "1" if kind == "patient" else "0"
        row = dict(sample_id=sid, group_id=sid, label=group_label, official_split="")
        data[PATIENT].append(row)
        detail["patient_control_label"] = group_label
        if kind == "control":
            continue
        if not by_subject[sid]:
            counts["no_in_window_followup_after_qc"] += 1
            detail["outcome_status"] = "no_in_window_visit"
            continue
        minimum = min(d for d, _ in by_subject[sid])
        candidates = {v["visit_id"]: v for d, v in by_subject[sid] if d == minimum}
        if len(candidates) > 1:
            if sid in overrides:
                key = overrides[sid]["visit_id"]
                require(key in candidates, "tie decision must select a nearest in-window visit")
                used.add(sid)
                detail["tie_policy"] = "explicit_decision"
            elif len({v["outcome"] for v in candidates.values()}) == 1:
                key = min(candidates)
                detail["tie_policy"] = "same_code_first_visit_id"
            else:
                tied.append(sid)
                continue
        else:
            key = next(iter(candidates))
        selected = candidates[key]
        detail.update(visit_id=key, months=selected["months"])
        label = selected["outcome"]
        if label not in {"0", "1"}:
            counts["ambiguous_or_missing_outcome_after_qc_and_window"] += 1
            detail["outcome_status"] = "missing_or_ambiguous"
            continue
        data[OUTCOME].append({**row, "label": label})
        detail.update(outcome_status="included", outcome_label=label)

    require(not tied, f"conflicting nearest visits for {len(tied)} coded IDs: {tied[:10]!r}. "
            "Review the source records and supply --tie-choices. No outputs written.")
    require(set(overrides) == used, "tie_choices contains unused IDs")
    expected = {k: v for k, v in COHORT.items()
                if k not in {"source_lines", "min_month", "max_month", "target_month"}}
    for task, rows in data.items():
        labels = Counter(r["label"] for r in rows)
        for label, n in RULES[task]["labels"].items():
            k = f"{task}.label_{label}"
            expected[k] = n
            counts[k] = labels[label]
    warnings = check_counts(counts, expected, allow_count_mismatch)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for task, rows in data.items():
        save(out / f"{task}.csv", FIELDS, rows)
    save(out / "cohort_audit.csv", tuple(audit[0]), audit)
    payload = {
        "status": "screened_from_input_records",
        "counts": {k: counts[k] for k in expected},
        "cohort_counts_match": not warnings, "warnings": warnings,
        "selection": "QC first, 9-15 months inclusive, nearest 12 months, then validate label",
        "tie_policy": "recorded decision for different codes, lexical visit_id for identical codes",
        "recorded_tie_decisions": len(used),
        "same_code_automatic_decisions": sum(a["tie_policy"] == "same_code_first_visit_id" for a in audit)
    }
    report(out, payload, dict(subjects=subjects, followups=followups, tie_choices=tie_choices),
           [f"{task}.csv" for task in data] + ["cohort_audit.csv"])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subjects", "followups", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tie-choices", type=Path)
    parser.add_argument("--allow-count-mismatch", action="store_true", help="exploratory runs only")
    try:
        args = parser.parse_args()
        result = build(**vars(args))
        for warning in result["warnings"]:
            print("WARNING:", warning)
        print("Screening audit and task manifests written to", args.out)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
