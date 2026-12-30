# PRISM-GNN v2

This project provides tools for splitting, preprocessing, training, and evaluating IDEAS, IntrA, and ScanObjectNN. The model is defined in `training/prism_reference.py`, and the training entry point is `training/train.py`. Network configurations are available in `configs/architectures.json`; the correspondence between modules and equations is documented in `training/prism_reference.md`.

Model profiles and layer dimensions are defined in `configs/architectures.json`. Parameter counts and computational cost estimates are documented in [Parameter and Computational Costs](audit/budget.md). See [Project Record Index](audit/record_scope.md) for all associated records.

## 1. Model Configurations and Parameter Counts

The table below counts all trainable parameters in IDEAS binary-classification models, including both auxiliary classification heads. For M, seizure frequency is treated as continuous in these counts. Each categorical field is counted with one observed category and one additional index each for missing and unseen categories. During training, embedding sizes are determined from the vocabulary fitted in each fold.

| Network | G / GP | M-Pre | M-Full | Share of G parameters in the three classification heads |
|---|---:|---:|---:|---:|
| legacy, previous version | 852,446 | 1,086,304 | 1,087,328 | 2.03% |
| compact, same scale | 852,446 | 1,086,304 | 1,087,328 | 2.03% |
| candidate, default A | 7,563,422 | 8,093,344 | 8,094,368 | 46.95% |
| readout, alternative B | 7,562,398 | 8,092,320 | 8,093,344 | 88.60% |

Many MLPs in the previous version had a single 128-dimensional hidden layer, and each auxiliary classification head had 258 parameters. A retains 128-dimensional point and region representations, primarily expands the region encoder and classification heads, and reduces the size of networks repeatedly applied to individual point edges. Relative to the previous G, the two interaction rounds add 3,269,696 parameters, the three heads add 3,533,952, the fusion gate adds 16,512, and the point morphology blocks decrease by 109,184. The total increase is 6,710,976. The two auxiliary heads in A contain 2,367,492 parameters in total; if they were excluded from the original count, A would have 5,195,930 parameters under that counting convention.

Across the four point counts in the reference comparison, B has the closer multiply-accumulate estimates; its three heads account for 88.60% of G's parameters. The default configuration A allocates more parameters to the region encoder. To retain the previous version's weight keys and shapes, select `compact`. When comparing forward outputs between versions, also set `morphology_normal` to `input` and disable frame caching. See `training/prism_reference.md` for details.

## 2. Runtime Environment

Use an isolated Python environment in the project root. The reference training environment is Python 3.10.13, PyTorch 2.2.2, CUDA 12.1, and an RTX 4090 (see `configs/protocol.json`). Install the PyTorch version appropriate for your hardware.

```bash
python -m pip install -r requirements.txt
```

The workflow consists of data partitioning, preprocessing, training, and evaluation. Architecture accounting and project records are indexed in [Project Record Index](audit/record_scope.md).

## 3. Training and Evaluation

Follow `splits/README.md` to verify `assignments.csv` together with the `report.json` written beside it, then follow `preprocess/README.md` to verify point clouds, clinical tables, and the ordering of priors. The `--index` argument points to an index of original NPZ files. Data augmentation is updated each epoch during training.

IDEAS outcome prediction with PRISM-GNN-G, fold 1, seed 42. Specify a new output directory for each run; `--check-only` validates the inputs without training.

```bash
python training/train.py --experiment ideas_outcome__prism_g__geometry__stratified --profile candidate --assignments private/assignments.csv --index private/point_index.csv --fold 1 --seed 42 --out runs/g_A_f1_s42
```

- For GP, use `ideas_outcome__prism_gp__prior__stratified` and provide `--atlas-map private/atlas_map.csv --region-prior private/region_prior.npy`. For M-Pre and M-Full, use `ideas_outcome__prism_m__pre__stratified` and `ideas_outcome__prism_m__full__stratified`, respectively, and provide `--clinical private/clinical.csv` in addition to the GP inputs. Each fold's vocabulary is fitted independently on its training samples.
- G accepts no model-side prior. The region-stratified sampling in the main protocol still requires vertex region labels. For soft priors, provide `left_prior` and `right_prior` in the original vertex order. With an atlas mapping alone, the script uses unsmoothed one-hot priors, which may lead to nearly fixed point-to-region assignments.
- Region self-loops are allowed by default. Add `--exclude-self-loops` separately to mask the diagonal before sparsemax as an independent ablation. Inspect `result.best_validation_graph` in `run.json`. If `fraction_rows_self_only` is close to 1, first verify the region-prior diagonal, coordinate scale, and original self-loop convention. Determine these settings using validation data only.
- Upon completion, PRISM training saves `run.json`, `history.csv`, `best.pt`, and `predictions.csv`. Clinical models also save `fitted.json`. Preserve the run status, categorical vocabularies, and configuration with the weights. Store each run with its individual predictions, configuration, and weights; keep comparison tables and engineering records separate.

## 4. File Index

| File | Information available for verification |
|---|---|
| `training/legacy_v1.py` | Previous forward implementation; shares the loss functions in `training/objective.py` with the current version |
| `training/prism_reference.md` | Equations, tensor dimensions, and implementation conventions |
| `audit/parameters.csv`, `module_delta.csv`, `layer_parameters.csv` | Per-module and per-layer trainable parameters for four implementations and four variants, including counts excluding auxiliary heads |
| `audit/*_shapes.json`, `training/checkpoint_guide.md` | Local model comparison by parameter keys and tensor shapes |
| `audit/budget.md`, `costs.csv` | Computational-cost estimates, edge-count assumptions, and reference-budget comparison |
| `audit/record_scope.md` | Project records and corresponding interfaces |
| `configs/protocol.json`, `implementation_defaults.json` | Experiment protocol, implementation defaults, and configuration provenance |
| `configs/run_plan.csv`, `baselines/README.md` | Experiment matrix (69 configurations, 1,485 planned runs), comparative methods, and adapter requirements |
| `evaluation/README.md` | Per-fold prediction evaluation and reference-metric comparison |

When comparing weights, verify the dimensions of `stages.0.encode`, `head`, `point_head`, and `region_head`, and parameter sharing across interaction rounds. Match configurations, logs, and checkpoints by run ID.
