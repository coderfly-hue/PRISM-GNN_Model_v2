# Model Weight and Architecture Verification

Compare model architectures using **parameter names and shapes**, and confirm configurations using model summaries, training logs, and version records. `inspect_checkpoint.py` reads structural information only: it does not fit models, execute forward passes, or modify weights. Computation paths or parameter values may differ even when all names and shapes match.

## Step 1. Select Comparison Targets

Run the commands below from the project root to compare the IDEAS geometry model's shape table against the `candidate` and `legacy` G configurations.

```bash
python training/inspect_checkpoint.py --input private/found_shapes.json --reference audit/candidate_g_shapes.json --out private/check_candidate
python training/inspect_checkpoint.py --input private/found_shapes.json --reference audit/legacy_g_shapes.json --out private/check_legacy
```

Both shape tables describe the project models; `legacy` corresponds to the previous implementation. Record the source, task, model variant, and version for each comparison. When comparing clinical layers of M, use the same information set and training-fold categorical vocabularies. Before comparing across tasks, verify input-channel counts and class counts.

Use a new `--out` path each time. If `--reference` is omitted, the script generates only the input signature and shape table.

## Step 2. Read by File Type

**JSON shape tables** map each parameter name to a list of dimensions, with scalars represented by empty arrays. The input-layer weight and bias in `audit/candidate_g_shapes.json` are as follows.

```json
{
  "stem.0.0.weight": [128, 7],
  "stem.0.0.bias": [128]
}
```

In a trusted environment, use `{k: list(v.shape) for k, v in model.state_dict().items()}` to export shapes from a model object. Do not copy parameter values or training data.

**safetensors** reads only the length field and JSON header, checking data-index boundaries against file size without reading weight contents. Both the header and JSON table are limited to 100,000,000 bytes. Stop if unsupported data types, duplicate keys, out-of-bounds indices, or overlapping indices are encountered. Reference tables support JSON and safetensors.

```bash
python training/inspect_checkpoint.py --input private/found.safetensors --reference audit/candidate_g_shapes.json --out private/check_header
```

**PyTorch files** are refused by default. Explicitly enable `--trusted-torch` only for verified local files of known provenance, created by yourself or trusted collaborators. Be particularly cautious with older PyTorch versions: even `weights_only=True` does not guarantee that unknown files are safe. If provenance is unclear, preserve the original file and use a separate JSON shape table provided by a trusted source. Do not switch to ordinary pickle, disable restrictions, or add unknown objects to the loading allowlist to bypass an error.

```bash
python training/inspect_checkpoint.py --input private/found.pth --trusted-torch --reference audit/candidate_g_shapes.json --out private/check_pth
```

The script uses `torch.load(..., weights_only=True, map_location="meta")`. It supports direct tensor dictionaries in `.pt`, `.pth`, `.pth.tar`, `.ckpt`, and `.bin` files, or a unique top-level key among `state_dict`, `model_state_dict`, `model`, `net`, and `ema_state_dict`. If multiple versions are present, identify which branch the training script saved and which was used for inference, then specify the exact top-level key using an argument such as `--state-key model_state_dict`. Fully serialized models, TorchScript, and objects requiring unrestricted loading are outside this interface. Stop if restricted-mode loading fails.

If every input key has the same verified fixed prefix not present in the reference keys, add `--strip-prefix module.` and repeat the comparison in a new directory. This option affects only the input and requires every key to have the prefix. Preserve the initial comparison results without prefix removal.

## Step 3. Interpret the Outputs

| File or field | Verification method |
|---|---|
| `shapes.json` | Shape table sorted by name after removing explicitly specified prefixes. It can serve as input or reference for subsequent comparisons. |
| `signature.json` | Summary of tensor counts, element counts, module sizes, index hints, and available data types. JSON shape tables do not contain data-type information. |
| `state_elements` | Sum of dimension products for all entries. Scalars count as 1; empty tensors with a zero-sized dimension count as 0. Includes buffers and potentially duplicated shared parameters. |
| `parameter_elements_estimate` | Estimate excluding suspected buffers whose final key component is running_mean, running_var, or num_batches_tracked. Other buffers, frozen parameters, and weight sharing cannot be reliably identified; `verified_trainable_parameters` is left blank. |
| `elements_by_parent` | Sum of elements for keys under the same immediate parent module, useful for identifying layers with large parameter-count differences. `elements_by_first_component` additionally summarizes by the first key component. |
| `indexed_groups` | Inspect direct numeric indices. Only when numbering is consecutive from 0 is depth reported under the assumption that each index corresponds to one block. Gaps may reflect parameter-free activations, pooling, or dropout. |
| `hints_if_prism_naming` | Interpret only if key names follow this package's conventions. layers and stages indicate morphology-layer counts and interaction-stage counts, respectively; condition.value indicates variable count; stem.0.0.weight indicates input channels; prototype under stages indicates region count and hidden width; the final linear layer of head indicates class count. |
| `comparison.json` | `missing_from_input` lists reference-only keys, `extra_in_input` lists input-only keys, `different_shape` lists matching names with different shapes, and `matched_count` counts only identical names and shapes. `state_elements_delta` is the input element count minus the reference element count. |
| `shape_sha256` | Digest of only the compact, whitespace-free, key-sorted UTF-8 shape JSON. It excludes data types, tensor values, and filenames and cannot establish equality of weight-file contents. |

Determining the **exact** parameter count requires a corresponding trusted model definition and initialization configuration. If a trusted model object is available, run `sum(p.numel() for p in model.parameters())` and `sum(p.numel() for p in model.parameters() if p.requires_grad)` to verify total and trainable parameter counts, respectively. If the same weights are invoked repeatedly across several stages, actual invocation counts cannot be inferred from indices alone. Neighborhood sizes, sampling, data partitions, loss coefficients, and training seeds must also be checked against logs and configurations.

