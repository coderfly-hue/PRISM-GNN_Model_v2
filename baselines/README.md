# Comparative Methods Guide

This directory organizes comparative methods, adapter requirements, evaluation procedures, and comparison tables. Record each backbone repository, version, modifications, and training configuration.

| File | Purpose |
|---|---|
| `registry.json` | Read `methods[method ID].specified` for the settings recorded for each method. For late fusion, also consult the underlying method associated with `backbone`. Each entry carries the mechanism, integration recommendation, and adapter notes. |
| `reference_metrics.csv` | Aggregate comparison metrics for 69 configurations, indexed by `method,task,setting,sampling`. |
| `versions.csv` | Version-registration table for 18 methods (see the status field in each record). Record the source location, version, configuration, adapter patches, environment lock file, pretraining records, launch command, tuning records, and supporting evidence for each method. |
| `verify.py` | Verify coverage using the Python standard library: method counts, fusion backbones, comparison-row coverage, version rows and control sets. |

Run the following command in the project root.

```bash
python baselines/verify.py
```

## 1. Matched Experimental Conditions

| Task or additional comparison | Methods and information sets | Common input and retraining requirements |
|---|---|---|
| IDEAS postoperative outcome, main geometry comparison | 11 point-cloud backbones and G | 2,048 points per hemisphere. Anatomical-region-stratified FPS; seven channels consisting of coordinates, normals, and curvature. Labels are used only for sampling; backbones do not access atlas or clinical data. |
| IDEAS postoperative outcome, two alternative sampling protocols | GSPoint and G | Hemisphere-wise coordinate-based FPS or uniform sampling without replacement. Retrain for each input protocol, using the same partition and five seeds. |
| IDEAS patients versus healthy controls | 11 point-cloud backbones and G | Geometry only. Do not directly input clinical or demographic fields. |
| IntrA vessel segments | 11 point-cloud backbones and G | 2,048 points and seven channels; grouped by complete vessel model. Use class-balanced training sampling and balanced loss. Lesion annotations are for explanation evaluation only. |
| ScanObjectNN | 11 point-cloud backbones and G | PB_T50_RS, 1,024 points, XYZ only as external input, 15 classes. Follow the official train/test split; draw validation samples from the training set only. |
| IDEAS postoperative outcome, clinical fields only | Clinical MLP and Clinical XGBoost, each with Pre and Full | Do not input point-cloud or region information. |
| IDEAS postoperative outcome, multimodal | 5 late-fusion backbones and M, each with Pre and Full | Within the same information set, use identical patients, point clouds, preoperative anatomical information, clinical fields, and partitions. |
| IDEAS postoperative outcome, prior only | GP | Preoperative anatomical priors and no clinical fields. |

**Scope of the results table.** There are 48 standard geometry experiments, 4 sampling comparisons, 16 clinical or multimodal experiments, and 1 GP experiment, for a total of 69 configurations. OA and mAcc are recorded as percentages; all other metrics keep decimal notation. Blank cells mean the corresponding metric was not recorded for that row. The main Pre table carries only AUC and AUPRC; Brier score and ECE for M-Pre are recorded separately. The GP configuration is listed together with the ablation variants. Rounded aggregate values cannot recover individual predictions and must not be used to select partitions, adjust models, or screen random seeds.

## 2. Thirteen Base Methods

The table lists backbone and clinical-model settings. Citation keys identify bibliography entries; record the method and code version separately.

| Method ID | Method and recorded settings | Version record | Citation key or framework |
|---|---|---|---|
| `dgcnn` | **DGCNN** · Neighborhood size 20, embedding dimension 1,024 | `versions.csv` | `wang2019dynamic` |
| `point_transformer` | **Point Transformer** · Neighborhood size 16, feature width 64 | `versions.csv` | `zhao2021point` |
| `pointmlp` | **PointMLP** · Embedding dimension 64, neighborhood size 24 | `versions.csv` | `ma2022rethinking` |
| `pointnext` | **PointNeXt** · Initial width 32, neighborhood size 32 | `versions.csv` | `qian2022pointnext` |
| `repsurf` | **RepSurf** · Neighborhood size 8, umbrella surfaces | `versions.csv` | `ran2022surface` |
| `ptv3` | **PTv3** · Patch size 128, encoder width 64 | `versions.csv` | `wu2024pointtransformer` |
| `pointmamba` | **PointMamba** · Token width 256, group size 32 | `versions.csv` | `liang2024pointmamba` |
| `spectral_informed_mamba` | **Spectral Informed Mamba** · Spectral neighborhood size 16, embedding width 128 | `versions.csv` | `bahri2025spectral` |
| `pointmil` | **PointMIL** · Instance embedding width 128, attention pooling | `versions.csv` | `devries2025interpretable` |
| `gspoint` | **GSPoint** · Neighborhood size 16, smoothing strength 0.3 | `versions.csv` | `yuan2026graph` |
| `eckconv` | **ECKConv** · Neighborhood size 16, convolution kernel width 64 | `versions.csv` | `kim2026learning` |
| `clinical_mlp` | **Clinical MLP** · Hidden layers 128 and 64, embedding dimension 16, dropout 0.3 | `versions.csv` | PyTorch |
| `clinical_xgboost` | **Clinical XGBoost** · 400 trees, depth 3, learning rate 0.03, row and column sampling both 0.8, binary logistic objective | `versions.csv` | XGBoost |

### Shared Training Protocol and Classification Heads

- **Training protocol.** Use a unified protocol with backbone-specific parameters initialized from the corresponding implementation and tuning performed on validation data only. For backbones originally intended for segmentation or general representations, replace the head with global pooling, a two-layer MLP, dropout, and a final linear classifier while preserving the core feature-extraction module. Record the pooling scheme, hidden widths, and activation functions for each method.
- **Training protocol.** Neural networks use the same task-specific training budget and evaluation script, with separate training runs for seeds 42–46; partitions do not change with the seed. For medical tasks, use class balancing based on `n/(C×n_c)` in the training fold and select models by validation AUC. ScanObjectNN uses multiclass cross-entropy and validation OA for selection. XGBoost uses the tree settings in the table and does not use the neural-network AdamW optimizer, gradient clipping, mixed precision, or learning-rate schedule.
- **Class-balanced loss.** Medical neural networks use a shared class-balanced loss; the PRISM family uses γ=2. The current baseline configuration extends γ=2 to the neural comparisons and records this implementation choice. PRISM's hierarchical auxiliary losses and graph regularization apply only to models with the corresponding modules. Training-fold class counts are calculated from the membership list before resampling. Record pretraining sources, search ranges, and trial counts with the run.

### Backbone Integration

The recommendations below describe the integration used in this project. The right-hand column lists the settings to record with each adapted backbone. All indexing, neighborhood construction, pooling, and sequence scanning must be performed within individual samples.

| Method and mechanism | Integration recommendation | Adapter settings |
|---|---|---|
| **DGCNN** · Dynamic graphs in feature space and EdgeConv. | Feed each sample's point features into EdgeConv in the expected layout; begin width changes with the paired features of the first layer. Construct graphs independently per sample and check that the embedding output has 1024 dimensions. | Channels used for first-graph distances, self-loops, EdgeConv stacking, and pooling combinations |
| **Point Transformer** · Local vector self-attention. | Pass positions and features separately and enforce sample boundaries in neighborhoods. When a batch contains multiple objects, each point's 16 neighbors must come from the same object. | Layer count and width scaling, positional encoding, downsampling rules, and attention grouping |
| **PointMLP** · Residual pointwise MLP. | Adapt the input projection to the matching channel count, gather point features and coordinates together using group indices, and preserve residual paths. Check group size and embedding dimension. | Backbone variant, number of grouping centers, local normalization, and number of residual blocks |
| **PointNeXt** · Multiscale hierarchical feature extraction. | Perform the backbone's internal hierarchical grouping and downsampling on the common point set. Disable its original augmentation to avoid duplicating augmentation in the shared pipeline. | Model scale, hierarchical strides, radii, blocks and channels per stage |
| **RepSurf** · Local umbrella surfaces. | Construct local umbrella surfaces from coordinates, keeping supplied normals and curvature aligned with sampling indices. Check numerical stability of degenerate triangles using repeated points. | Inclusion of center points in neighborhoods, vertex order, normal orientation, degeneracy handling, companion backbone |
| **PTv3** · Serialized neighborhood mapping and Transformer. | Construct coordinates, features, and sample boundaries, supplying spatial indices required by the chosen implementation. Preserve the inverse serialization mapping to exclude padding from readout and prevent cross-sample attention. | Grid resolution, serialization order, layer count, head count, padding, and attention implementation |
| **PointMamba** · Space-filling curve ordering and state-space modeling. | Generate 256-dimensional tokens from groups of 32 points. Record group centers and sequence order, initialize state independently for each sample, and check that the number of valid groups is unchanged by ordering. | Number of groups, ordering curve and direction, state dimension, depth, selective-scan operator version |
| **Spectral Informed Mamba** · Organizes point sequences using graph Laplacian spectral information. | Compute the spectral order per sample. Link nearest neighbors, spectral bases, and point indices; recompute when augmentation changes geometry. Repeat inference on the same point set to check ordering stability. | Graph weights and Laplacian normalization, spectral dimension, sign and repeated-eigenvalue handling, solver, state-space implementation |
| **PointMIL** · Multiple-instance learning and intrinsic point-level explanations. | Form a separate bag for each sample, preserve instance attention pooling, and mask invalid instances. For explanation evaluation, save the mapping from instances back to original point indices. | Instance granularity and count, instance encoder, attention scoring, and mapping point-level attribution back to the input |
| **GSPoint** · Smooths graph connections and enhances local geometric descriptors. | Check that the smoothing strength is passed to the backbone's graph-smoothing module. Save the indices and training artifacts of all three sampling protocols separately; do not substitute main-experiment weights for retraining. | Smoothing operator, applied layers and iterations, local descriptors, graph refresh frequency, implementation version |
| **ECKConv** · Continuous SE(3)-equivariant coordinate convolution kernels. | Pass positions, vectors, and scalars according to backbone conventions; rotate normals consistently with coordinates. Compare outputs and intermediate features before and after rigid transformations to check that adaptation preserves equivariance. | Kernel parameterization, orders and channel types, equivariant readout, neighborhood truncation, numerical tolerance |
| **Clinical MLP** · Structured data only, including standardized continuous values, categorical embeddings, and missingness indicators. | Concatenate training-fold-standardized continuous fields, a 16-dimensional embedding for each categorical variable, and observation indicators. Pass them through hidden layers of 128 and 64 units and map to binary classes. | Activation, normalization, exact dropout placement, vocabularies, unknown-category encoding |
| **Clinical XGBoost** · Structured data only, fold-specific preprocessing, binary logistic objective. | Combine continuous values and indicators with categorical one-hot encodings fitted on the training fold. Map column sampling to colsample_bytree and set random_state to the run seed. Output the recurrence-class probability. | Software version, categorical and missing-value handling, column sampling level, sample weights, regularization, tree-building method, early stopping |

Each row of medical point-cloud `features` is ordered as `x,y,z,nx,ny,nz,κ`; ScanObjectNN has only `x,y,z`. If a backbone receives coordinates separately, record whether the remaining features also contain XYZ. If serialization, grouping, or downsampling changes position ordering, preserve original point indices and upsampling/downsampling mappings. Model calls for the main geometry comparison must exclude `prior`, clinical vectors, and missingness indicators.

## 3. Clinical Fields and Five Late-Fusion Methods

**Information availability.** Continuous fields are fitted on the training set of each fold only, and missing values are set to zero after standardization. Categorical fields use learnable embeddings in neural networks. The code names below are this package's conventions, corresponding to preprocessing outputs; map database column names, units, and recording times to these fields.

| Setting | Fields used in this package | Information boundary |
|---|---|---|
| Pre | `duration_pre, age_pre, age_onset, freq_pre, lesion_side, sex` | Age and disease duration are measured up to the preoperative assessment. Actual surgical location, pathology, age at surgery, and their missingness indicators are not part of this set. |
| Full | `duration_full, age_surgery, surgery_location, pathology_group, age_onset, freq_full, lesion_side, sex` | Includes actual surgical location and postoperative pathology. Must not be interpreted as strictly preoperative prediction. |

**Encoding conventions in this package.** Merge by `sample_id` with the partition of the same fold. Read only the fields explicitly listed for the current information set in `fitted.json` and their `__observed` indicators: 1 means observed and 0 means missing. Categorical ID 0 is reserved for missing values, and 1 for unseen categories. Do not use sample ID, role, fold number, or outcome as prediction inputs. Record the categorical handling of XGBoost and the mapping of column sampling to `colsample_bytree=0.8` with each fit.

**Information sets.** Region embeddings or region-wise pooling are both admissible. The five late-fusion backbones are evaluated under both information sets; record each model's region injection method, clinical branch, fusion-layer widths, and freezing strategy. Supplying only original geometry and clinical data to baselines would omit anatomical information under otherwise matched conditions.

**Recommended integration.** Start each of the five backbones from its base settings. Map valid point features to original point indices, then apply region-wise pooling using the same preoperative region mapping matrix `P`. Do not merge labels into 32 regions based solely on their numeric identifiers. If no reliable mapping is available, mark the multimodal run as not ready.

1. Compute `R = (P.T @ H) / (P.sum(0)[:, None] + ε)` for each sample, where `H` denotes backbone features aligned with input points. Maintain a fixed region order, set empty regions to zero, and record validity indicators.
2. Use the backbone's global feature together with the region representations flattened in fixed order as the geometry vector. Concatenate the penultimate representation of the clinical branch before the final classification head. Avoid introducing clinical variables into point-neighborhood calculation or backbone propagation.
3. Select fusion-head settings using validation folds only, and record input dimensions and layer-by-layer architecture. If the implementation changes region injection, clinical encoding, or joint training, save it as a separate implementation version.

| Late-fusion ID | Version record | Backbone-specific adaptation |
|---|---|---|
| `pointnext_late` | `versions.csv` | Preserve the final-stage set features and record the correspondence between centers and original points. |
| `ptv3_late` | `versions.csv` | Recover sample boundaries and valid tokens, mask padding, then extract the sample vector. |
| `pointmamba_late` | `versions.csv` | Aggregate valid sequences per sample and record the sampling groups and centers corresponding to tokens. |
| `gspoint_late` | `versions.csv` | Preserve graph-smoothed outputs and original point indices; do not use clinical values as graph-construction distances. |
| `eckconv_late` | `versions.csv` | Concatenate the clinical representation after forming sample-level invariants in the equivariant branch. |

## 4. Internal Fusion Ablations

The following 12 rows are registered separately in `prism_ablation`. They do not increase the number of external methods. Variants containing auxiliary variables share the geometry backbone with priors. Information-availability ablations hold shared preoperative fields, patients, partitions, priors, and geometry backbone fixed.

| Variant | Implementation |
|---|---|
| Point-level representation only | Point-level readout only; record which auxiliary losses are retained. |
| Region-level representation only | Region-level readout only; record whether the point-level head is still trained. |
| Point and region concatenation | Concatenate both global representations without adaptive weighting. |
| Adaptive point-region fusion | Combine representations using adaptive weights; record differences from the GP adaptive-fusion variant. |
| GP adaptive fusion with evidence consistency | Enable priors and evidence consistency without structured variables. |
| Full late concatenation | Concatenate the Full clinical summary after the geometry readout of the prior-enabled backbone. |
| Full region-feature modulation | Enable region-feature modulation and disable the conditional relation gate; record whether the final classifier still concatenates the clinical summary. |
| Pre late concatenation | Concatenate only the Pre clinical summary after the geometry readout of the prior-enabled backbone. |
| Strictly preoperative | Use Pre only and enable region-feature and relation modulation. |
| Preoperative plus surgical information | Hold Pre fields fixed and add actual surgical location and corresponding observation indicators. Record the exact field list. |
| Preoperative plus histopathology | Hold Pre fields fixed and add pathology grouping and corresponding observation indicators. Record the exact field list. |
| Full information | Use all eight Full fields and their observation indicators; enable region-feature and relation modulation. |

Reference AUC values are 0.840 for GP without evidence consistency and 0.836 for adaptive point-region fusion. Keep the two experiment identifiers separate until other switches, loss functions, and run records are checked. Age at surgery belongs to Full, so it should not automatically be included in "preoperative plus surgical information".

## 5. Secondary Comparisons and Diagnostic Methods

### The Three Logistic-Regression Models Use Different Fitting Data

| Purpose | Inputs and target | Training and evaluation |
|---|---|---|
| Whether missingness patterns alone discriminate outcomes | Eight Full missingness indicators, which can be represented as `1 − observed`. Target: postoperative recurrence. | Use the same patient partitions and fit on training folds. In each test fold, additionally permute whole mask rows 100 times. Perform 2,000 stratified patient-level bootstrap replicates within test folds. |
| Demographic confounding | Age and sex only; target: patient versus control. | Use the same five participant folds as geometry models, fit preprocessing and models on training folds only, and pool out-of-fold AUC. Additionally perform 1:1 matching without replacement within test folds, with identical sex and age difference no greater than 5 years; when acquisition-protocol matching is added, require the same protocol. Resample in pairs. |
| Detecting prediction errors | M-Pre scores `1 − predicted-class probability` and `1 − cross-layer Spearman correlation`; prediction errors constitute the positive class. | Evaluate the two scores individually. Fit the combined model **only on its corresponding validation fold**, evaluate AUROC, AUPRC, and AURC on the test fold, and estimate the paired AUROC difference relative to confidence alone. |

Record the solver, regularization strength, convergence tolerance, and software version with all three models. Also record the candidate order and the handling of equal distances for demographic matching, and the handling of undefined correlation coefficients for error detection.

### Other Comparison Protocols

| Comparison | Participating external methods and procedure |
|---|---|
| IDEAS random point dropout | PTv3, PointMamba, GSPoint, ECKConv. 0% to 50%, in 10-percentage-point increments. |
| IDEAS geometric perturbations | PTv3, GSPoint, ECKConv. Keep original partitions and weights fixed; recompute normals and curvature after deformation. Apply identical perturbations and average pooled out-of-fold AUCs over five independent realizations. |
| IDEAS Full additional masking | Mean-imputed Clinical MLP and PointNeXt and GSPoint late fusion participate in independent random masking. Structured and empirical-pattern controls include GSPoint late fusion. Both masking experiments are compared with M without missingness-state embeddings. Preserve naturally missing values, obtain empirical masks from training folds, and match the number of newly missing entries in random controls. |
| Computational cost | Compare DGCNN, PointNeXt, PTv3, PointMamba, GSPoint, and ECKConv at 4,096 points. Also compare GSPoint and G inference cost from 1,024 to 8,192 points with batch size 1, 100 warm-up runs, and 1,000 timed runs, including dynamic graph construction. |
| IntrA attribution | DGCNN gradients, PTv3 attention, and PointMIL are compared with the framework with or without evidence-consistency loss. Explanation IoU uses the highest-scoring 20% of points; localization checks whether the top-scoring point is a hit. Stability uses noise with standard deviation 0.01 repeated 10 times and calculates rank correlation. Record gradient aggregation, attention layers and heads, point mapping, and deletion increments. |
| IDEAS attribution | Saliency gradients, gradient × input, random ordering, low-evidence ordering, point evidence, and projected region evidence from the same M-Pre. Delete 5%, 10%, 15%, and 20% of points, keep clinical variables fixed, and track the probability of the originally predicted class. |

## 6. Verification Order

1. **Verify data first.** Every sample, role, fold, sampling index, and input channel must be traceable. Training and validation must not use test labels. Use the same partitions for all methods and record partition seeds separately from training seeds.
2. **Verify adapters next.** Run a small-batch forward pass and record output dimensions, classification head, valid point count, and parameter count. The comparison set uses these parameter counts: DGCNN 1.84 M, PointNeXt 4.10 M, PTv3 46.2 M, PointMamba 12.4 M, GSPoint 8.9 M, and ECKConv 10.7 M. Parameter count is only a coarse check; implementations of the same scale can still differ.
3. **Verify aggregation last.** In cross-validation, first average the five seed-specific probabilities for each sample within the same fold. Use pooled out-of-fold predictions for AUC, AUPRC, and calibration. Select thresholds by maximizing Youden's index on validation folds; calculate threshold-dependent metrics per test fold and average them equally. For ScanObjectNN, compare results across seeds on the official test set.
