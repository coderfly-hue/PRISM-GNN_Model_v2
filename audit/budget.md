# IDEAS Parameter and Computational Cost Audit

Parameter counts are computed layer by layer for the configured architecture profiles. Computational costs are analytical multiply-accumulate estimates for single-sample forward passes. The recorded budget below is the comparison target; numerical agreement does not by itself establish measured runtime, predictive accuracy or memory usage.

## Comparison Results

The reference budget lists computational costs for four point counts of G and one point count of M. M is compared with M-Full here, which contains eight clinical variables. Each categorical variable in the candidate architectures is counted with one observed category. The reference row for G is expressed in GFLOPs, while the other rows use GMAC; the two are directly comparable only when one multiply-accumulate counts as one operation.

| Architecture | G parameters | G 1,024 | G 2,048 | G 4,096 | G 8,192 | M parameters | M 4,096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | 7.6 M | 1.7 | 4.0 | 10.2 | 29.2 | 8.1 M | 10.6 |
| legacy | 852,446 | 3.511 | 7.449 | 17.031 | 43.014 | 1,087,328 | 17.134 |
| compact | 852,446 | 3.401 | 7.330 | 16.873 | 42.705 | 1,087,328 | 16.977 |
| candidate | 7,563,422 | 1.871 | 4.089 | 10.211 | 29.199 | 8,094,368 | 10.617 |
| readout | 7,562,398 | 1.749 | 3.989 | 10.155 | 29.232 | 8,093,344 | 10.561 |

- `legacy` denotes the first version's computation path, using the layer widths of `compact`, constructing local frames in the forward pass, and computing all region pairs. It is retained for comparison only. Small models can still have high computational costs because the same per-edge MLP weights are repeatedly applied.
- G with `candidate` matches the budget at 4,096 and 8,192 points when rounded to one decimal place. The 1,024- and 2,048-point estimates exceed the budget values by 0.171 and 0.089, respectively. Its two layers of region encoding and similarity projection account for 2,926,848 parameters. Even with only one active edge per region, 1,024 points require approximately 1.771 GMAC.
- With the default edge count, `readout` reproduces the budget at all four G counts and at the single M count to one decimal place. Its main and auxiliary heads hold 6,700,038 parameters, 88.6% of G, and its 1,024-point estimate sits close to the 1.75 rounding boundary.
- For both larger models, M adds 530,946 parameters and approximately 0.406 GMAC relative to G. The conditioned region-edge network has 394,881 parameters and requires approximately 0.403 GMAC including weighted aggregation. If the training-fold vocabularies of the four categorical variables have a total of V observed categories, add `128 × (V − 4)` parameters. The unseen-category and missing-value indices are already counted separately. If seizure frequency is encoded categorically, revise the assumption of four continuous and four categorical variables.

## Counting Conventions

The computation assumes d=128, k=16, K=32, two independent point-region interaction rounds, and binary classification. Hidden-layer lists in configurations specify intermediate widths only; empty lists indicate direct linear mappings. Each biased linear layer from input width u to output width v contributes `uv + v` parameters and `uv` multiply-accumulates per call. Normalization affine parameters, embeddings, learnable prototypes, biases, and both independent auxiliary classifiers are included in parameter counts. Bias-free projections are counted by the size of their weight matrices. The main head and both auxiliary heads are each computed once.

1. Represent the number of multiply-accumulates as `aN² + bN + c`. Estimate pairwise point distances by their equivalent dot products, counting 128 feature dimensions, 3 coordinate dimensions, and 3 normal dimensions per morphology block. The coefficient a for two blocks is 268. If local frames are computed within the forward pass, additionally count `3N²` for coordinate-pair search and `192N` for weighted centers and covariance. The cached path moves frame construction to preprocessing; its cost still exists. Frames are updated whenever input coordinates or sampling change.
2. Per-point and per-neighbor-edge linear layers contribute to b. Fixed components such as region pairs, region encoders, and global classifiers contribute to c. The first layer of the interaction gate is projected separately for point and region components. Feature aggregation, evidence weighting, normal dot products, and local coordinate transformations are included. Sorting, indexing, eigendecomposition, nonlinear activations, normalization, scalar addition and subtraction, and memory reads and writes are not counted individually.
3. A mean edge density of 21.6% is used, estimated from 32² directed positions including self-loops, with `round(0.216 × 1024) = 221` active edges per round. This value parameterizes the estimate and does not truncate the model: the network uses its actual nonzero edges. The lower and upper bounds of the sparse path are one and 32 edges per row, or 32 to 1,024 edges for the entire graph, and `costs.csv` reports both extremes. Region similarity is still calculated for all positions. The M relation gate and conditioned messages are applied once after the final interaction round, both counting all 1,024 pairs.
4. `costs.csv` records a, b, c, parameter counts, and point counts. The minimum and maximum estimates vary only the edge count and are not statistical confidence intervals. If one multiply-accumulate is counted as two floating-point operations, refer to `two_FLOPs_per_MAC_G`. Analytical cost figures depend on the analysis tool, operator coverage, and the multiply-accumulate convention, so state the convention alongside any comparison. M values at the remaining point counts follow the same quadratic form.

## Quadratic Form of the Estimates

Each profile is described by `aN² + bN + c` with the coefficients below, taken from `costs.csv`. The coefficients are fixed by the layer widths and the adopted active-edge count; only N varies between rows.

| Profile | a | b (G) | c (G) | c (M-Full) |
|---|---:|---:|---:|---:|
| legacy | 271 | 3,013,522 | 140,758,272 | 244,144,128 |
| compact | 268 | 3,013,330 | 34,479,616 | 137,865,472 |
| candidate | 268 | 1,342,674 | 215,035,648 | 620,804,608 |
| readout | 268 | 1,364,242 | 70,756,096 | 476,525,056 |

For `candidate` and `readout`, a is set by the two point-morphology blocks, b by the per-point and per-edge layers, and c by region pairs, region encoders and the classification heads. The b term dominates below about 5,000 points (b/a ≈ 5,010 for `candidate`) and the quadratic term above it, so `compact` carries a large cost at high point counts despite its small parameter count.

## Recalculation

Run the following commands from the project root. The accounting uses only the Python standard library. The second command outputs module-level parameter and multiply-accumulate counts at 4,096 points. The last command writes an estimate using the full-edge upper bound to a new file.

```bash
python training/compute_budget.py --check --details
python training/compute_budget.py --edges 1024 --out dense_estimate.csv
```

`--check` verifies consistency between the script and the packaged tables. For a specific training fold, add `--observed-levels` followed by the total number of observed categories across the four vocabularies and use `--out` to save independent results. Preserve the configuration version, edge count, and counting convention with each recalculation.
