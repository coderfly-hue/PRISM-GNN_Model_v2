# Project Record Index

| Record | Contents |
|---|---|
| `configs/protocol.json`, `configs/implementation_defaults.json`, `configs/architectures.json` | Protocol, implementation defaults and architecture profiles. Method settings and run metadata are recorded in the corresponding fields. |
| `configs/experiments.json`, `configs/run_plan.csv`, `configs/learning_rates.csv` | Experiment matrix, fold/seed schedule and learning-rate schedule. |
| `audit/parameters.csv`, `audit/*_shapes.json`, `audit/costs.csv` | Code-derived parameter counts, tensor shapes and analytical computation estimates. Architecture widths are compared against the recorded computational budget. |
| `baselines/reference_metrics.csv`, `evaluation/fold_reference.csv` | Aggregate metrics for all comparison configurations, indexed by method, task, setting and sampling. |
| `splits/schemas/`, `preprocess/schemas/` | Input table layouts used by the partitioning and preprocessing tools. |
| `evaluation/predictions_binary.csv`, `evaluation/predictions_scan.csv` | Prediction-table layouts for the medical and ScanObjectNN tasks. |

Training uses the partition, input and configuration files specified by each run command. Training and evaluation results are linked to their run IDs, input checksums, weights and prediction records. Parameter, cost and metric tables are aggregate records; per-sample predictions are written by the training and evaluation scripts into the run directories.
