# Point-Cloud and Clinical Variable Preprocessing

Preprocessing uses **per-sample point clouds, structured clinical tables, and partition tables**. Validate vertex files, atlas mappings, region priors, the clinical data dictionary, and the point index before processing. MRI segmentation and surgical outcome annotation are upstream tasks.

## 1. Verify Inputs

| Task | NPZ keys for each sample | Records kept with the inputs |
|---|---|---|
| `ideas_outcome`, `ideas_patient_control` | `left_xyz`, `right_xyz`. Main experiments also require `left_region`, `right_region`. Optional: `left_normals`, `right_normals`. | Release version, preoperative surface type and vertex order, original left/right orientation, spatial units, atlas version, treatment of unknown regions and medial wall, quality-control records |
| `intra` | Separate `xyz` and released `normals` for each segment (PCA is used by this tool when normals are missing; record this deviation) | Mapping from segments to complete vessel models and alignment of mesh vertices with normals. Lesion annotations are excluded from classification. |
| `scanobjectnn` | `xyz` only, with 1,024 rows for the PB_T50_RS version | Official train and test indices, instance IDs, vertical axis, and input point count. If the input contains another point count, first determine the original conversion rule to 1,024 points; this tool does not truncate automatically. |

- `xyz` and normals are finite real-valued matrices, both of shape N×3; normals must be nonzero. The region-label vector for each hemisphere has shape N and may contain integers or Unicode strings. Region-label vectors, normals, and vertices must be aligned row by row. Pickle is disabled. Do not concatenate class labels, participant identifiers, lesion annotations, or postoperative information into point features.
- For IDEAS point clouds, store coordinates `L` and `R` and region labels `labL` and `labR` separately for the left and right hemispheres. Use `np.savez_compressed(path, left_xyz=L, right_xyz=R, left_region=labL, right_region=labR)` to write the NPZ. Save reliable normals as well when available.
- The point index uses the fields `sample_id,path` (`schemas/point_index.csv`). Each ID corresponds to one file; relative paths are resolved against the directory containing the index. Use traceable, de-identified IDs and preserve leading zeros. First verify the complete partition using the package's `splits` tools; IDEAS must satisfy `sample_id=group_id`.
- Provide `--atlas-map` only for GP and M on the IDEAS outcome task, or for comparisons explicitly using an atlas. The atlas mapping schema is `schemas/atlas_map.csv`: `hemisphere` is `left` or `right`, `region` denotes the original label in that hemisphere, and `target` is the common index 0–31. Keep the confirmed atlas mapping with the inputs; do not sort labels arbitrarily or take their modulo. If a verified region-level adjacency prior exists, use `--region-prior` to supply a numeric 32×32 NPY file in the corresponding target order. If no adjacency prior is supplied, the output omits that key. Verify region-graph settings before running GP/M.
- Partition tables, point indices, clinical statistics, and sample files must be stored in a controlled directory. Verify the data-use agreement before sharing.

### When Per-Vertex Prior Confidence Is Available

The assignment scores use `β log(A + ε)`; the prior loss uses row-normalized A. Validate the confidence matrices and their axis order using the following input requirements.

- When preoperative atlas confidence is available, include both `left_prior` and `right_prior` in the same original NPZ. Their shapes are the numbers of original vertices in the left and right hemispheres, respectively, × 32; column j corresponds to `target=j` in the atlas mapping. Each entry must be a finite real number in [0,1], and every row must contain at least one positive entry. Rows need not sum to 1. These matrices are read only for the IDEAS outcome task when region-stratified sampling and `--atlas-map` are used. G may share the source files without reading these matrices.
- You may also store `prior_targets=np.arange(32)` and `left_prior_index=np.arange(len(L))`, `right_prior_index=np.arange(len(R))`. These sequences must come from verified correspondences. If input row indices or target order differ, first determine the actual correspondence and explicitly reorder. The tool does not infer regions from maximum probabilities or infer atlas semantics from file order.
- If axis declarations are absent, the matrices are read using the **positional order** of original vertices and targets. In this case the reader applies the positional convention to the original rows and columns and checks dimensions, values, atlas coverage, and index remapping. Output fields `metadata.prior_vertex_order` and `metadata.prior_target_order` distinguish explicit ordering from positional conventions. An error is raised if confidence is provided for only one hemisphere, or if axis declarations are present but the corresponding matrices are missing.
- Extract inputs consistently using the FPS and post-dropout retained indices. Write the original soft-confidence values into `prior`, without clipping, smoothing, or row normalization. The anchor of each region is the confidence-weighted mean coordinate; stop if the total mass of any region is zero. Values are converted to floating-point tensors for model calculation. Region adjacency `region_prior` is a separate K×K matrix whose row and column orders must match the target order.
- `metadata.prior_source` is `provided_confidence` for supplied per-vertex confidence, `atlas_one_hot` when only atlas mapping is available and one-hot vectors are used, and `none` when no prior is used. With a one-hot prior, β=1, τ=0.5, ε=10⁻⁸, and all other scores equal, the probability ratio of a nonmatching region to the matching region is approximately 10⁻¹⁶, resulting in nearly fixed assignments. Record the sources of one-hot mappings and per-vertex confidence separately when comparing priors.

## 2. Running Preprocessing

Run commands from the project root. Dependencies are Python, NumPy, and SciPy. The workflow reads point clouds together with their partition, atlas, and clinical inputs.

### Single-Sample Processing

Validation and test sets use fixed sampling with augmentation disabled. Use the same sample ID for single-sample and batch processing. All output files and directories must use new paths.

Use the actual `sample_id` from the point index for `--sample-id`, and set `--input` and `--output` to the corresponding controlled paths. Select `--sampling`, `--atlas-map`, and `--region-prior` according to the experiment configuration. IntrA and ScanObjectNN use their respective task names and original NPZ inputs.

### Per-Fold Export

Use the same `assignments.csv` to link point clouds and clinical variables. For other tasks, change the task, index, and partition table together. Medical tasks use folds 1–5; ScanObjectNN uses fold 1. Batch processing writes `index.csv`, containing IDs, roles, and output filenames, only after all files have been processed. If a run fails partway through, its remaining partial outputs cannot be used as a complete fold.

```bash
python preprocess/points.py --task ideas_outcome --index private/point_index.csv --assignments private/ideas_outcome_v1/assignments.csv --fold 1 --output private/points_f1_s42_e1 --seed 42 --epoch 1
python preprocess/clinical.py --data private/clinical.csv --assignments private/ideas_outcome_v1/assignments.csv --fold 1 --setting pre --out private/pre_fold1
python preprocess/clinical.py --data private/clinical.csv --assignments private/ideas_outcome_v1/assignments.csv --fold 1 --setting full --out private/full_fold1
```

Each batch export covers **one training epoch only**. During training, call `preprocess.points.process` in the data loader to update augmentation for the current epoch, or generate a separate directory for each epoch. Do not repeatedly reuse the randomly augmented files from the first epoch throughout training. Validation and test outputs may be cached. Use common sampling settings across methods for the same sample and run training separately for seeds 42–46. When sample IDs, point sources, and seeds are identical, compare `features` element by element between the main GP/M and G experiments to ensure consistent inputs.

```python
import numpy as np
from preprocess.points import process

with np.load(source_npz, allow_pickle=False) as data:
    arrays = process(data, task="ideas_outcome", role=role, sample_id=sid,
                     seed=run_seed, epoch=epoch, sample_seed=2026)
features = arrays["features"]  # Use only this matrix as the common raw input for all methods
```

## 3. Point-Cloud Processing Rules

| Stage | Methodology | Current implementation and settings |
|---|---|---|
| IDEAS | Preserve original left/right orientation; 2,048 points per hemisphere, with at least 16 points in each nonempty region, allocated in proportion to original vertex counts, and FPS within regions. Atlas-free FPS and equiprobable sampling without replacement per hemisphere are two additional experiments. | Solve `sum(max(16,a*n_i))=2048` per hemisphere, using largest-remainder rounding. Start from a random point, apply Euclidean FPS without repeated indices, then shuffle within the hemisphere. Raise an error if any region has fewer than 16 original vertices or if total allocation is infeasible; do not merge or duplicate vertices. |
| IntrA | 2,048-point FPS; short segments are sampled with replacement during training and repeated deterministically for validation and testing. | Retain original points for short segments and fill the deficit with replacement for training; otherwise cycle through the original order. Duplicate rows of the same original vertex in a short segment share one jitter realization. Estimate PCA on deduplicated coordinates and map results back. Class-balanced sampling is part of constructing training batches; do not duplicate minority-class records here. |
| Normalization and normals | Subtract each sample's centroid and divide by maximum radius plus ε. IDEAS uses 16 local neighbors and ε=10⁻⁸. Curvature equals the smallest eigenvalue divided by the sum of three eigenvalues plus ε. External Scan input is xyz only. | Sample before whole-sample normalization. Extend 16 neighbors and ε to all three datasets. Use Gaussian-weighted covariance excluding the center point; σₚ defaults to the distance to the 16th neighbor and can be set to a positive value with `--sigma-p`. If source normals are unavailable, use the smallest-eigenvalue eigenvector with sign oriented relative to the centroid; verify complex folds. Raise an error for fewer than 17 distinct coordinates. |
| Augmentation | Training only. Medical: rotation ±10°, scaling 0.9–1.1, jitter standard deviation 0.005 clipped to ±0.02, point-dropout fraction ≤0.10. Scan: rotation 0–360° around the vertical axis, scaling 0.8–1.2, translation ±0.1 per axis, jitter standard deviation 0.01 clipped to ±0.05, point-dropout fraction ≤0.20. | Apply rotation, isotropic scaling, translation (Scan), Gaussian jitter, PCA, and point dropout in this order. Medical rotation uses a random unit axis; Scan defaults to the y-axis, adjustable via `--vertical`. Sample uniformly within each range and rotate source normals consistently. Replace dropped rows with retained points to maintain the point count; process IDEAS hemispheres separately and keep indices and priors synchronized. |
| Region initialization | G has no external atlas prior. IntrA and Scan use geometric FPS anchors; IntrA uses distance-based soft initialization. GP/M use atlas priors, with default K=32. | G uses FPS anchors. IntrA and Scan use normalized inverse distances as a replaceable weak initialization. GP/M prioritize supplied confidence; if absent, retain the one-hot alternative and provenance flag. Initialize anchors using region-weighted centroids. |
| Randomness | Methods share partitions and point sets and use five training seeds. A separate stability analysis uses 10 independent samplings. | `--sample-seed` defaults to 2026 (see `configs/protocol.json`). Point sampling, initialization, and training augmentation use independent random streams derived from sample IDs; augmentation also includes the run seed and epoch. For sampling-stability analysis, record 10 separate sampling seeds. Do not treat them as training seeds. |

**NPZ Output Conventions**

- `features` is float32. Medical inputs are ordered as x, y, z, nx, ny, nz, κ. Scan has only x, y, z; normals and curvature in `internal_pca` are for internal PRISM use only.
- `frames` is an N×3×3 float32 matrix, sharing the same weighted PCA as curvature before point dropout and mapped back consistently using dropout indices. Its columns for each point are the largest-eigenvalue direction t₁, cross product n×t₁, and smallest-eigenvalue direction n. Orient the largest-absolute-value component of t₁ positively. When normals are supplied, orient n so its dot product with the supplied normal is nonnegative; external normals remain input features. Without normals, determine the sign relative to the centroid. This orientation follows the reference implementation; basis-vector stability still needs checking for repeated or nearly repeated eigenvalues. Metadata `frames_source=shared_pre_dropout_pca` records the choice. Frames are only an internal cache and must not be concatenated as additional input channels.
- `source_index` corresponds to zero-based row indices of input vertices. For IDEAS, the first and last 2,048 rows reference the left and right hemispheres, respectively. Also save `center`, `normalization_divisor`, `dropout_replaced`, and parameters readable via `json.loads(str(data["metadata"]))`. These are for auditing and cannot be used as model inputs.
- `anchors` has shape 32×3, and `initial_assignment` is an N×32 initialization matrix for IntrA and Scan. G does not read the anatomical `prior` or treat the initialization matrix as external supervision. Output `prior` only when atlas mapping is explicitly supplied, and output `region_prior` only when a region-prior file is available.
- Robustness experiments must separately record point loss, local occlusion, nonuniform resampling, correlated displacements along normals, and additional masking of clinical variables. Preserve original missing values when masking. Record experimental perturbations separately from training augmentation; do not apply them to the validation and test sets for the main results.

## 4. Clinical Variables and Temporal Boundaries

For IDEAS outcome prediction, the clinical table (`schemas/clinical.csv`) contains one row per participant. Leave unobserved cells blank. First convert missing-value codes identified in the original dictionary to whitespace or empty cells; numeric zero is treated as an observed value. Keep units consistent within each field, especially the time unit of seizure frequency.

| Input columns | Pre | Full | Definition and verification notes |
|---|:---:|:---:|---|
| `duration_pre`, `age_pre` | ✓ | | Disease duration and age at preoperative assessment. Do not substitute values inferred backward from the surgery date. |
| `duration_full`, `age_surgery` | | ✓ | Disease duration for the full information set and age at surgery. Verify the duration definition against the data dictionary. |
| `age_onset`, `lesion_side`, `sex` | ✓ | ✓ | Age at onset, lesion laterality on preoperative MRI, and sex. |
| `freq_pre`, `freq_full` | Former | Latter | Separate preoperative and full-information seizure-frequency fields. Verify time windows before using the same data source. |
| `surgery_location`, `pathology_group` | | ✓ | Actual surgical location and postoperative pathology group. Pre excludes both values and their missingness indicators. |

This tool reads only fields in the specified information set and checks that each assigned ID has a record. Each fold is fitted independently, and `fitted.json` and `encoded.csv` are saved. The former contains results fitted on training rows only. The latter contains `sample_id,role`, each variable's value, and its corresponding `field_name__observed` field. Observation indicator δ=1 means observed, and δ=0 means missing; when a missingness indicator is needed, calculate 1−δ. IDs and data roles are for linking only and must never be used as classification features.

- Fit means and standard deviations for continuous fields using nonmissing entries in the training fold only. Apply z-standardization, then impute missing values with 0. Standard deviations are computed as population standard deviations (ddof=0); the divisor for a constant column is set to 1. Frequency is continuous by default; if the data dictionary defines ordinal bins or categories, use `--frequency-type categorical`. Stop if an entire training fold has no observations for a variable. Verify the variable's availability rather than using validation or test data to fit it.
- Surgical location, pathology, laterality, and sex are categorical by default. Training vocabularies are sorted lexicographically. Missing ID is 0, categories observed but unseen during training are 1, and known categories start at 2. Category IDs serve as indices only; neural networks should use learnable embeddings, with vocabulary size plus 2 rows in the embedding table. The script does not fit model weights. Configure XGBoost categorical processing separately according to the comparative-method guide.
- Correct strictly preoperative inputs also depend on dates, value sources, and time windows. A field whitelist can prevent prohibited columns from being encoded, but cannot detect values whose field names are correct while their actual collection times are incorrect.
