# PRISM-GNN Forward Interface and Equation Correspondence

The model is defined in `prism_reference.py`. The table below maps each stage to its modules, using IDEAS binary classification dimensions.

## Entry Point and Outputs

The training entry point automatically calls `build(cfg, clinical_schema)`. Individual configurations are taken from `configs/experiments.json`. The clinical schema for training is fitted using `preprocess/clinical.py` on the corresponding fold. Dimensions B, N, K, d, C, and M denote batch size, point count, region count, feature width, class count, and clinical variable count, respectively.

| Mode | Batch inputs |
|---|---|
| All modes | `features` is B×N×7, except ScanObjectNN, which is B×N×3. Supply `anchors` of shape B×K×3. Optional `frames` has shape B×N×3×3, with the final dimension indexing axes. |
| ScanObjectNN | Additionally supply `internal_pca` estimated from XYZ, of shape B×N×4. This is used only for internal model normals and curvature. |
| IntrA, ScanObjectNN | Additionally supply the geometric initialization `initial_assignment`, of shape B×N×K. External anatomical priors must not be supplied. |
| GP, M | Additionally supply `prior` and `region_prior`, of shapes B×N×K and B×K×K, respectively. Both must follow the same region order. |
| M-Pre, M-Full | Additionally supply `clinical` and `observed`, both B×M. Field ordering must follow the corresponding preprocessing `fitted.json` exactly. |

The returned `logits`, `point_logits`, and `region_logits` are unnormalized B×C scores. The final interaction outputs `S`, `adjacency`, and `region_features` have shapes B×N×K, B×K×K, and B×K×d, respectively. The latter contains representations after optional variable modulation. Point and region evidence `point_evidence` and `region_evidence` have shapes B×N and B×K, respectively. The model also returns `fusion_weights`; M additionally returns `variable_evidence` and `conditioned_adjacency`. Losses are computed separately by `objective.py`.

## Dimensions Established by the Equations

The shared dimensions are d=128, k=16, K=32, and T=2. The point morphology depth L_P and T are separate algorithmic variables. The final column documents architecture profile A as configured in the current implementation. Linear-layer dimensions are written from input to output. Profile definitions are recorded in the [Project Record Index](../audit/record_scope.md).

| Stage and code | Constraints or inputs/outputs | Choices for A |
|---|---|---|
| stem | Input consists of 3 coordinate components, 3 normal components, and 1 curvature component, followed by an MLP, normalization, and activation. | 7 → 128 → 128, followed by LayerNorm and GELU. Scan uses input dimension 3. |
| frame and geometry.local_pca_frames | Gaussian-weighted covariance; construct tangent plane and normal in descending eigenvalue order. | 16 neighbors, excluding center; σₚ defaults to distance to the 16th neighbor. Orient the largest-absolute-value tangent component positively, orient the normal by the supplied direction, and use a cross product to maintain a right-handed orthogonal basis. |
| knn and Morphology | Mixed distance includes coordinates, unoriented normal difference, curvature, and hidden features. The 6-dimensional edge descriptor includes 3 local displacement components, distance, signed normal dot product, and curvature difference. | Process queries in blocks of 256, computing exact distances to all points and excluding self. Index selection is not differentiated. Use the third column of the local frame as the normal. Mesh normals remain as input and for orientation. |
| layers | Attention scoring and messages share an input of dimension 2d+6=262. Apply softmax over neighbors, concatenate aggregated features with the current point, add a residual connection, and apply LayerNorm. | L_P=2, each block independent. score: 262 → 16 → 1; message: 262 → 64 → 128; update: 256 → 128 → 128. |
| stages query, position, prototype | Divide the feature dot product by √d, subtract the positional term, optionally add β log(A+ε) according to the configuration, and apply temperature-scaled softmax over regions. | query is 128×128; position is initialized to the 3×3 identity; prototypes are 32×128, with normal initialization standard deviation 0.02. Interaction rounds do not share parameters. |
| encode | Weighted mean, per-dimension dispersion, and 3D center total 259 dimensions. | 259 → 1024 → 1024 → 128. Calculate using weighted second moments, preserving the correction for denominator ε, and clamp negative rounding errors to zero. |
| sim, message | Add structural prior, spatial Gaussian term, and cosine similarity; apply sparsemax row-wise. The relative region descriptor already contains a feature difference, and the explicit message concatenation includes it again, giving input size 3d+4=388. | sim has no bias. Message: 388 → 512 → 128, invoked only on nonzero edges; add residual and LayerNorm. Can switch to a full-edge comparison. |
| b, gate, context | The point-region gate receives [h, r, h−r], multiplies by S, and normalizes by row. Context feedback additionally uses a channel-wise sigmoid gate. | Gate: 384 → 32 → 1, with the first layer split into equivalent sums of point and region contributions. Channel-wise gate: 256 → 128. Feedback: 128 → 256 → 128. Recompute assignments in the next round from updated point representations. |
| condition | M only, applied once after two interaction rounds. Embeddings for variable value, type, and observation state, attention aggregation, region affine modulation, edge gating, and additional propagation. | Each continuous variable has its own linear projection; each categorical variable has its own embedding, with one row each for missing and unseen categories. Modulation: 128 → 128 → 256; edge gate: 384 → 512 → 1; message: 256 → 512 → 128. |
| point, region, project, blend | Separate point and region attention aggregation, followed by projection and fusion, with Bf equal to 2 or 3 branches. | Both evidence streams use bias-free projections and tanh. Projection width is 128; fusion-weight network: 128×Bf → 128 → 128 → Bf. |
| head, point_head, region_head | The main head receives the fused vector; auxiliary heads receive the unprojected point and region vectors, respectively. | All three heads have independent parameters and use 128 → 1024 → 1024 → 2. Dropout 0.3 is applied only before the final linear layer of the main head. |
| objective | Main classification plus auxiliary cross-entropy, prior, assignment, graph entropy, graph smoothness, evidence, and prediction-consistency losses. | Use the final interaction only. Graph losses use original adjacency and region features after optional conditioning. For prediction consistency, calculate KL separately from the stop-gradient main distribution to the two branch distributions, then average. Medical focal loss uses log(p+ε); Scan uses cross-entropy. |

Unless specifically noted, MLPs use GELU between hidden layers. Obtain an independent configuration through `settings("candidate")`, modify `widths` or `options`, place it in `cfg["architecture"]`, then call `build(cfg, schema)`. Arrays list intermediate widths only; an empty array represents a direct linear mapping. Save any new architecture under a separate name, repeat layer-wise accounting, and update the corresponding reference tables.

## Numerical Comparison with the Previous Implementation

`legacy_v1.py` retains the previous forward implementation. For comparison, use `compact`, set `options.morphology_normal` to `"input"`, do not pass the frame cache, and load the same `state_dict` into both models.

The two network versions can be compared tensor by tensor under identical weights, inputs, and normal conventions. When sparse normalization lies exactly at the support-set boundary, subgradient conventions and rounding affect results. Numerical verification records are indexed in the [Project Record Index](../audit/record_scope.md).

The cache uses the same weighted PCA after augmentation and before point dropout, mapping duplicated vertices back by index. If the cache is absent, the model computes frames directly on the current point set; duplicated coordinates, repeated eigenvalues, and tied neighbors may cause discrepancies. For IntrA and Scan, first-round anchors use 90% FPS point coordinates plus 10% of the geometric-initialization assignment centroid; subsequent rounds use the original FPS anchors. The ratio is configurable in `configs/architectures.json`; see the record index for the configuration history.

## Self-Loops and Region Priors

The sparsemax row vector includes all K candidates. The stability analysis excludes self-loops, while training keeps the diagonal by default and passes it to sparsemax.

Evaluate the effects of self-loops and point-to-region assignment confidence on propagation separately. Graph-structure diagnostics are indexed in the [Project Record Index](../audit/record_scope.md).

With self-loops only, no information propagates across regions, and the region similarity projection may receive entirely zero gradients. If β=1, τ=0.5, ε=10⁻⁸, and all other scores are equal, the probability ratio of an unselected region to the selected region under a one-hot prior is approximately 10⁻¹⁶. Even when cross-region edges are restored, point-to-region assignments may remain fixed by the prior. Verify original confidence, adjacency diagonals, spatial scale, and training masks separately. Observed behavior varies with the priors and data. The network uses the actual nonzero edges; it does not fix an edge count.
