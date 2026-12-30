# Prediction Evaluation

Evaluation uses `assignments.csv` and `report.json` from the partitioning workflow. The script first verifies the task and the partition-file checksum. For each evaluation, select either a prediction CSV for one method, sampling protocol, and information set, or its corresponding results directory. In directory mode, files named `predictions.csv` are read recursively.

## Prediction Columns and Commands

- Prediction-table schemas: `predictions_binary.csv` and `predictions_scan.csv`. Medical tasks require probabilities p0 and p1 for every validation and test sample in each fold under seeds 42, 43, 44, 45, and 46. For the outcome task, p1 denotes recurrence; other medical tasks follow the label conventions of this package. If the model outputs logits, convert them according to the model definition and verify class ordering. Do not treat hard class predictions as probabilities.
- For ScanObjectNN, provide p0 through p14 for official test samples, with fold number 1. Validation rows may be included but are excluded from final metrics after verification. Ground truth and group IDs come from the partition table; an optional label column can also be supplied for consistency checks. Each probability vector must be finite, nonnegative, and sum to 1.
- Threshold-dependent metrics require validation predictions. If only combined out-of-fold (OOF) results are available, first recover test-fold numbers using the partition tools. Do not select thresholds on test data or duplicate a single prediction file five times.
- For paired comparisons, explicitly specify and record the bootstrap random seed. The commands below use `2026`. The JSON output path must be a new file.

```bash
python evaluation/evaluate.py --task ideas_outcome --assignments private/ideas_outcome_v1/assignments.csv --predictions private/runs/G --compare private/runs/GSPoint --bootstrap-seed 2026 --out private/paired.json
python evaluation/evaluate.py --task scanobjectnn --assignments private/scan_v1/assignments.csv --predictions private/runs/ScanG --out private/scanG.json
```

## Metric Calculation Conventions

1. For medical tasks, test probabilities from the five seeds are first averaged for each participant or vessel segment within each fold. AUC, AUPRC, and calibration for the outcome task use pooled out-of-fold probabilities. Per-fold AUC is calculated separately. Pooled AUC is also calculated independently for each seed; report the mean and sample standard deviation of the five values. The arithmetic mean of five fold AUCs must not replace pooled AUC.
2. For each fold, select the threshold maximizing sensitivity plus specificity minus one on its validation set and apply that fixed threshold to the test set of the same fold. Accuracy, balanced accuracy, sensitivity, specificity, precision, F1, and MCC are averaged equally across folds. The evaluator first averages the validation probabilities and selects the largest threshold among tied finite candidates; p1 greater than or equal to the threshold is classified as 1. Precision is set to 0 if there are no positive predictions. The evaluator records the selected threshold in its JSON output.
3. The evaluator reports both average precision (AP) and the trapezoidal area under the precision-recall curve. ECE compares maximum class probability with corresponding correctness, using 15 equal-width bins by default, adjustable with `--bins`. Ties in maximum probability are resolved in favor of the smaller class index. The bin count and boundaries can be changed with `--bins`; the integration method is fixed to the trapezoidal rule. For Scan, OA and mAcc are computed independently for each seed and reported as percentages.
4. Paired comparisons require the same IDs, partitions, and seeds; results are calculated as the first method minus the second. For medical tasks, the output is the difference in pooled AUC; for Scan, it is the OA difference in percentage points. Perform 2,000 paired bootstrap replicates: sample participants within folds and classes for IDEAS, sample complete source models within folds and retain all their segments for IntrA, and sample original physical objects while retaining all views and seeds for Scan. Paired intervals cannot be computed without object IDs. Confidence intervals use the 2.5th and 97.5th percentiles.
5. IDEAS also reports the conventional unadjusted two-sided paired DeLong p-value; leave it blank when the variance is zero. The module's `holm(pvals)` function can correct a predefined family of comparisons. Comparison families are defined by the caller, so the script applies no automatic correction. Training sets overlap across folds; interpret intervals in light of the partition, sample, and model conditions.

Comparison tables: `fold_reference.csv` and `baselines/reference_metrics.csv`. Record-level indexing is documented in the [Project Record Index](../audit/record_scope.md).
