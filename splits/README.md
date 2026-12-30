# Data Partitioning and Inclusion/Exclusion Verification

**Sample partition membership is determined by per-sample manifests or logs.** Input schemas are in `schemas/`. When partition membership changes, use the new partition version for training and evaluation.

## 1. Select a Partitioning Method

Run all commands from the project root. `private/` denotes the controlled input directory for the study; adjust paths to your local setup. Outputs must be written to unused directories. CSV files use UTF-8 and ASCII commas. Values are case-sensitive, and IDs are read as strings with leading zeros preserved.

| Available records | Preferred operation | What is preserved |
|---|---|---|
| Original manifests of all three roles per fold, data-loader exports, or equivalent records | `verify` | Validate existing roles without repartitioning |
| Only per-participant or per-segment out-of-fold predictions with test-fold numbers | `from-oof` | Preserve test folds; fill training and validation membership using the new rule |
| Official ScanObjectNN train/test partition and recorded validation IDs | `from-val` | Preserve official boundaries and validation membership |
| Eligible-sample manifest and group mapping only | `rebuild` | Split according to specified rules and record partition parameters |
| Aggregate cohort counts | Consult `constraints.json` and `conditional_fold_counts.csv` | Check counts only; requires separate sample membership records |

For prediction records covering all five training seeds, first verify that each ID has the same test-fold assignment across methods and seeds, then deduplicate to one row per ID. Preserve original log paths, versions, fold-number mappings, and checksums. Select partition seeds, validation proportions and samples independently of aggregate performance metrics.

## 2. Verify the Four Tasks

Task definitions and cohort-count constraints are listed in `constraints.json`. The IDEAS release reference is OpenNeuro DOI `10.18112/openneuro.ds005602.v1.0.0` (citation key `IDEASds005602`); record the version used in each run.

| Task argument | Task constraints | Partition settings and required records |
|---|---|---|
| `ideas_outcome` | 396 participants: class 0, seizure-free, 220; class 1, recurrence, 176. Patient-stratified five-fold cross-validation with three training folds, one validation fold, and one test fold per round. | Required: QC records, IDs, fold numbers, validation order, and partition seed. |
| `ideas_patient_control` | 428 patients and 96 controls, 524 total. Five participant-level folds, geometry only. | Here, 1 denotes patients and 0 denotes controls, with stratification and next-fold validation. |
| `intra` | 1,909 segments: 1,694 healthy and 215 aneurysmal, from 103 complete vessel models, using source-grouped stratified five-fold cross-validation. | Here, 1 denotes aneurysmal and 0 denotes healthy. Record segment-to-source-model mapping and validation order. The script warns if the total number of source groups in the actual manifest differs. |
| `scanobjectnn` | PB_T50_RS, 15 classes. Preserve the official test set and stratify validation samples from the official training set only. | Class indices are 0–14. Record official files, instance mapping, and validation membership or proportion. Approximately 15,000 samples and 2,902 instances are release-scale counts and must not be imposed as exact subset row counts. |

If fold-size differences and per-class count differences across folds are all at most 1, the outcome task has four test folds of 79 participants (44+35) and one of 80 (44+36). The patient-control task may have three folds of 105 participants (19+86), one of 105 (20+85), and one of 104 (19+85). The two counts in parentheses are for classes 0 and 1, respectively. The partitioning script assigns fold numbers; these counts constrain cohort size only. IntrA's source grouping can result in unequal folds, so segments need not be evenly distributed.

Five training seeds share a fixed partition, and outer test sets cover each eligible sample exactly once for medical tasks. ScanObjectNN uses a single official partition, represented by the script as `fold=1`. The hyperparameter sensitivity experiment uses a fixed validation fold and seed, which are stored with the run configuration.

## 3. Generate Two Manifests from IDEAS Records

Use the participant and follow-up tables (`schemas/subjects.csv` and `schemas/followups.csv` define their schemas) to generate eligible-sample manifests. If manifests are already established, proceed directly to Section 4. Screening uses completed surface QC assessments; imaging QC is performed upstream.

| File | Input requirements |
|---|---|
| `subjects.csv` | One row per participant. Use `sample_id` consistently for the same participant. `kind` is `patient` or `control`, and `surface_qc` is `pass` or `fail`. |
| `followups.csv` | One row per visit, for patients only. `sample_id` must exactly match the participant table; `visit_id` must be unique within each participant; `months` is the verified time after surgery in months and may be fractional. `outcome` is `0`, `1`, blank, or `ambiguous`. |
| `tie_choices.csv` | Optional. Use only when the closest follow-up visits are tied. Record the verified `sample_id,visit_id` for each participant and archive the decision rationale separately. |

```bash
python splits/ideas_cohort.py --subjects private/subjects.csv --followups private/followups.csv --out private/cohorts
```

1. Perform surface-quality screening on all 442 patients and 100 controls. Screening excludes 14 patients and 4 controls. The remaining 428 patients and 96 controls constitute the patient-control task, unaffected by missing outcomes.
2. For patients passing QC, screen for visits 9 to 15 months after surgery, inclusive. Exclude 26 patients without a visit in the time window. Select the visit closest to 12 months, then inspect the outcome for that visit. Exclude 6 patients with missing or ambiguous annotations; do not automatically substitute a more distant visit or impute the outcome.
3. When the closest visits are tied and their outcome encodings are identical, the script defaults to the lexicographically smallest visit ID and records the choice. If tied visits have conflicting encodings, stop; after reviewing original records, add `--tie-choices private/tie_choices.csv`. This tie-breaking policy is the implementation default. Unknown follow-up months must first be verified in the source table.
4. Output `ideas_outcome.csv`, `ideas_patient_control.csv`, `cohort_audit.csv`, and `report.json`. Verify inclusion/exclusion reasons, selected visits, and labels for each participant. Preserve participant inclusion and exclusion decisions independently of target cohort counts.

## 4. Partition File Structure

The four task manifests in `schemas/` have filenames corresponding to the task arguments. Each manifest contains only samples that pass screening for that task, with exactly one row per sample. Retain all four columns.

| Column | Meaning and considerations |
|---|---|
| `sample_id` | Stable unique identifier for each participant, vessel segment, or official point-cloud sample. Both IDEAS hemispheres, imaging derivatives, and auxiliary records link to this key. |
| `group_id` | Same as `sample_id` for IDEAS. For IntrA, enter the complete source vessel model ID; do not substitute a segment ID. For ScanObjectNN, prefer the original physical-object instance ID. |
| `label` | Task label defined in Section 2. Do not use class labels or lesion annotations as point features. |
| `official_split` | For ScanObjectNN only, enter official `train` or `test`; leave blank for other tasks. It must come from verifiable official files, not a random split. |

`assignments.csv` adds `fold,role` before the columns above. Medical tasks have five rows per ID, corresponding to outer folds 1 through 5. ScanObjectNN has one row per ID. Role values are `train`, `val`, or `test`. Use the same file across seeds and methods; for training, first fix the fold and then select by role. Only the training role may be used to fit standardization, imputation, categorical vocabularies, and class weights. Class-balanced IntrA training sampling is performed at data loading; never resample validation or test sets.

## 5. Import Existing Evidence

Replace task names, source files, and output paths before running. When importing complete manifests, provide at least `fold,role,sample_id`. Group, label, or official-split columns, if provided, are compared against the task manifest entry by entry. If only test folds are available, use `schemas/test_folds.csv`, with one row per eligible ID. If only the Scan validation list is recovered, use `schemas/val_ids.csv`.

```bash
python splits/partitions.py verify --task ideas_outcome --manifest private/cohorts/ideas_outcome.csv --assignments private/archived_roles.csv --out private/verified
python splits/partitions.py from-oof --task intra --manifest private/intra.csv --test-folds private/test_folds.csv --out private/intra_partial
python splits/partitions.py from-val --task scanobjectnn --manifest private/scanobjectnn.csv --val-ids private/val_ids.csv --out private/scan_import
```

`verify` checks manifests against the declared roles and reports inconsistencies. Map zero-indexed fold numbers to 1–5 while retaining the original IDs. `from-oof` preserves test membership, uses the next fold for validation, and assigns the remaining folds to training. If validation membership was also recovered, use `verify` to import the full role records.

## 6. Repartition Eligible Samples

The commands below set the partition seed to `2026` and the ScanObjectNN validation proportion to `0.10`. Fix partition rules before training and share the same partition across all five training seeds (42–46); record any change as a new partition version.

```bash
python splits/partitions.py rebuild --task ideas_outcome --manifest private/cohorts/ideas_outcome.csv --out private/ideas_outcome_v1 --seed 2026
python splits/partitions.py rebuild --task ideas_patient_control --manifest private/cohorts/ideas_patient_control.csv --out private/ideas_patient_control_v1 --seed 2026
python splits/partitions.py rebuild --task intra --manifest private/intra.csv --out private/intra_v1 --seed 2026
python splits/partitions.py rebuild --task scanobjectnn --manifest private/scanobjectnn.csv --out private/scan_v1 --seed 2026 --val-fraction 0.10
```

- Each manifest is sorted lexicographically by ID. IDEAS uses shuffled `StratifiedKFold`, and IntrA uses shuffled `StratifiedGroupKFold`. In rounds 1–5 of medical tasks, folds 1–5 are the respective test folds, folds 2, 3, 4, 5, and 1 are validation folds, and the remaining folds are training folds. The outcome task uses three training folds, one validation fold and one test fold per round.
- ScanObjectNN preserves official test-set boundaries. Within the official training set, use `StratifiedShuffleSplit` stratified at the original object-instance level. The validation proportion is calculated by instance, so the sample-level proportion may differ. If the instance mapping is genuinely unavailable, leave all `group_id` values blank and explicitly add `--scan-samples-only`; stratification can then be performed only at sample level. In this situation, overlapping instances cannot be checked, and instance-level paired bootstrap cannot be reproduced. Instance IDs must come from a traceable mapping table.
- The partitioner requires every role in each fold to contain all classes. Missing classes, groups spanning multiple roles, repeated IDs within a fold, medical samples not assigned to exactly one test fold, or changes to the official test set cause the script to stop. IDEAS outcome has an additional whole-fold rotation check. If grouping errors occur, first verify the mapping and source files; do not split the same source group to obtain target counts.
- The script checks the configured cohort counts by default. Add `--allow-count-mismatch` only when intentionally investigating a different cohort; discrepancies are written to the report, and role and group checks still run. The ScanObjectNN release scale is contextual information; the script cannot independently verify whether user inputs include every official sample.
- Output `assignments.csv` and `report.json`. The report records source type, version, SHA-256 hashes of inputs and outputs, sample and group counts by fold, class distributions, and neural-network class weights calculated from the training counts of each fold. Save the report and CSV together. Hashes establish file consistency only. Check data licenses and de-identification requirements before external release.

## 7. Determine Partition Roles from Prediction Logs

If validation and test prediction CSVs are available, prioritize verification of these records. The tool reads only partition evidence, not scores, AUC, or prediction correctness to select samples. Record the corresponding logs, data versions and run identifiers for each imported role.

Each CSV must contain at least `sample_id,fold,role`. Optional `method,seed` columns distinguish experiments. If `task,label,group_id,official_split` are supplied, the script also checks them against the current task and eligible-sample manifest. Retain seeds and method columns to detect missing rows and conflicts across runs. Replace input paths with your local file paths before running.

| Explicitly selected mode | Required records | Membership derived by inference |
|---|---|---|
| `full` | Complete train, val, and test membership for each fold | No rows added; verify all records against the manifest and grouping rules |
| `val-test` | Complete val and test membership per fold, with no train rows | Assign the remaining eligible samples in the fold to train |
| `test-only` | Medical tasks only: complete out-of-fold test membership, each ID tested exactly once | Preserve test membership; determine val and train using the next-fold validation rule |
| `scan-val` | ScanObjectNN only: complete val logs and independently established validation sample count | Read official test membership from the manifest; the actual training portion is official train minus val |

Run `splits/from_logs.py` with the actual task manifest, prediction logs, and a new output directory. Select `--mode` according to the table above. For ScanObjectNN and designs requiring independent validation counts, pass the verified counts in fold order through `--expected-val-counts`.

- Multiple files may be supplied sequentially after `--logs`. By default, rows with matching `method,seed` in different files are treated as fragments of the same run, allowing scattered multi-fold logs to be merged. If a column is missing, that dimension is treated as unknown. If different files are independent complete records without identifying information in their columns, add `--separate-files`. In this case, each run within each file must be independently complete.
- Each `fold,sample_id` combination may occur only once within a run. Key sets and roles must match exactly across runs. The script rejects filling missing rows across methods or seeds and rejects extra roles incompatible with the selected mode. Without experiment identifiers, complementary fragments from different runs cannot be identified; verify their provenance first. If logs for an entire method or seed are lost, the script cannot detect the omitted run; check `runs` in the report.
- For medical tasks, `val-test` checks by default that each validation set corresponds to a complete test fold and that all test folds are used as validation exactly once. If the validation rule for patient-control or IntrA differs, take the five validation sample counts from independent training logs or loader counts and supply the verified counts through `--expected-val-counts` in fold order. IDEAS outcome always checks the complete rotation.
- Both ScanObjectNN `scan-val` and `val-test` take the validation-set size from a separate count. Before running, provide that independent count through `--expected-val-counts`, counting multiple samples of the same instance separately. Scan test logs alone do not identify validation membership. Matching counts do not guarantee correct IDs, and the number of surviving rows must not be used directly as an independent count. Where completeness is not confirmed, keep the existing evidence and do not assign missing validation rows to training.
- Output standard `assignments.csv`, per-row `role_evidence.csv`, and `report.json`. The `origin` column of `role_evidence.csv` names the rule that produced each row: `observed_in_log` (present in the log), `train_by_complement` (training complement of that fold), `official_test_from_manifest` (official test membership from the manifest), `new_validation_rotation` (validation fold of the rotation), and `train_after_new_rotation` (training side of the same rotation). The report records file digests, row counts, role counts, and run identifiers as `log_001`, `log_002`, and so on in input order. Preserve the execution command to map these back to local filenames.

Partition consistency is recorded in `report.json`; retain it with the imported assignments and role evidence.
