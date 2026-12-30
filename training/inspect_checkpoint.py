"""Export a name/shape signature and compare it with a reference, without fitting.

JSON shape tables and safetensors headers require only the Python standard library.
PyTorch deserialization is opt-in for trusted files and never falls back to pickle.
"""
import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
import hashlib
import json
from math import prod
from pathlib import Path
import re
import struct
import zipfile


MAX_HEADER = 100_000_000
BUFFER_NAMES = {"running_mean", "running_var", "num_batches_tracked"}
WIDTH = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "F8_E4M3FN": 1, "F8_E8M0": 1, "U16": 2, "I16": 2, "F16": 2,
    "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8,
    "F64": 8, "C64": 8, "C128": 16,
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        check(key not in obj, f"Duplicate key {key!r}")
        obj[key] = value
    return obj


def check_shape(name, shape):
    check(isinstance(name, str) and name.strip() and name.isprintable(),
          "Expected a printable, nonblank tensor name")
    check(type(shape) is list and len(shape) <= 128
          and all(type(x) is int and 0 <= x < 2**63 for x in shape)
          and prod(shape) < 2**63, f"Invalid shape for {name!r}")


def safe_header(path):
    """Read the 8-byte header size and JSON only. Inspect, never materialize, payload."""
    total = path.stat().st_size
    with path.open("rb") as f:
        size = f.read(8)
        check(len(size) == 8, "Missing safetensors length")
        n = struct.unpack("<Q", size)[0]
        check(0 < n <= min(MAX_HEADER, total-8), "Invalid safetensors header length")
        raw = f.read(n)
    check(len(raw) == n and raw.startswith(b"{"), "Invalid safetensors header")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    check(isinstance(header, dict), "Header must be a JSON object")
    meta = header.pop("__metadata__", {})
    check(isinstance(meta, dict) and all(isinstance(x, str) for x in meta.values()),
          "Invalid safetensors metadata")
    shapes, types, spans = {}, {}, []
    for name, spec in header.items():
        check(isinstance(spec, dict), f"Invalid specification for {name!r}")
        shape, dtype, offsets = spec.get("shape"), spec.get("dtype"), spec.get("data_offsets")
        check_shape(name, shape)
        check(isinstance(dtype, str) and dtype in WIDTH, f"Unsupported dtype for {name!r}: {dtype!r}")
        check(isinstance(offsets, list) and len(offsets) == 2 and
              all(type(i) is int and 0 <= i <= total-8-n for i in offsets) and
              offsets[1]-offsets[0] == prod(shape)*WIDTH[dtype], f"Bad byte range for {name!r}")
        spans.append(tuple(offsets))
        shapes[name], types[name] = shape, dtype
    end = 0
    for start, stop in sorted(spans):
        check(start == end, "Overlapping tensors or unindexed bytes")
        end = stop
    check(end == total-8-n, "Safetensors size does not match its index")
    return shapes, types


def torch_table(path, state_key):
    """Only called after an explicit trust decision by the caller."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            check(not any(name.split("/")[-1] == "constants.pkl" or "/code/" in name
                          for name in z.namelist()), "TorchScript archives are unsupported")
    try:
        import torch
    except ImportError as exc:
        raise ValueError("PyTorch is needed only for trusted PyTorch checkpoints") from exc
    try:
        obj = torch.load(path, weights_only=True, map_location="meta")
    except Exception as exc:
        raise ValueError("Restricted PyTorch loading failed. Supply a JSON shape table "
                         "or safetensors from the trusted source.") from exc

    def state(d):
        return (isinstance(d, Mapping) and len(d) > 0 and
                all(isinstance(k, str) and torch.is_tensor(v) for k, v in d.items()))

    check(isinstance(obj, Mapping), "Expected a state dictionary or a checkpoint mapping")
    if state_key is None and not state(obj):
        candidates = [k for k in ("state_dict", "model_state_dict", "model", "net", "ema_state_dict")
                      if k in obj and state(obj[k])]
        check(len(candidates) == 1, "Expected one model state. Select an explicit --state-key.")
        state_key = candidates[0]
    if state_key is not None:
        check(state_key in obj, "Specified state key is absent")
        obj = obj[state_key]
    check(state(obj), "The selected object must map tensor names directly to tensors")
    shapes = {k: list(v.shape) for k, v in obj.items()}
    return shapes, {k: str(v.dtype) for k, v in obj.items()}, state_key


def read_table(path, trusted_torch=False, state_key=None, strip_prefix=""):
    path = Path(path)
    check(path.is_file(), "Expected a regular input file")
    suffix = path.suffix.lower()
    types = {}
    if suffix in (".json", ".safetensors"):
        check(state_key is None, "--state-key applies to PyTorch files only")
        if suffix == ".json":
            fmt = "json_shapes"
            check(path.stat().st_size <= MAX_HEADER, "JSON shape table too large")
            shapes = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
        else:
            fmt = "safetensors_header"
            shapes, types = safe_header(path)
    elif suffix in (".pt", ".pth", ".ckpt", ".bin") or path.name.lower().endswith(".pth.tar"):
        check(trusted_torch, "Refusing PyTorch file. Only use --trusted-torch with a trusted origin.")
        fmt = "pytorch_weights_only_meta"
        shapes, types, state_key = torch_table(path, state_key)
    else:
        raise ValueError("Expected .json, .safetensors, .pt, .pth, .pth.tar, .ckpt or .bin")
    check(isinstance(shapes, dict) and shapes, "No tensor shapes found")
    clean, dtypes = {}, {}
    for k, v in shapes.items():
        check(k.startswith(strip_prefix), "Prefix must be shared by every input key")
        short = k[len(strip_prefix):]
        check_shape(short, v)
        check(short not in clean, "Tensor name collision")
        clean[short] = v
        if k in types:
            dtypes[short] = types[k]
    details = dict(source_format=fmt, state_key=state_key, stripped_prefix=strip_prefix,
                   dtypes=dtypes)
    return clean, details


def fingerprint(shapes):
    raw = json.dumps(shapes, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def prism_hints(shapes, groups):
    """Conditional interpretation only, assuming the naming scheme in prism_reference.py."""
    hints = {}
    for group, field in (("layers", "morphology_depth_LP"), ("stages", "interaction_stages_T"),
                         ("condition.value", "variable_count_M")):
        if group in groups:
            hints[field] = groups[group]["depth_if_one_block_per_index"]
    stem = shapes.get("stem.0.0.weight", [])
    if len(stem) == 2:
        hints["input_channels"] = stem[1]
    heads = [(int(key.split(".")[1]), shape) for key,shape in shapes.items()
             if re.fullmatch(r"head[.][0-9]+[.]weight", key) and len(shape)==2]
    if heads:
        hints["class_count_C"] = max(heads)[1][0]
    elif len(shapes.get("head.weight",[]))==2:
        hints["class_count_C"] = shapes["head.weight"][0]
    sizes = {tuple(v) for k, v in shapes.items()
             if re.fullmatch(r"stages[.][0-9]+[.]prototype", k) and len(v) == 2}
    if len(sizes) == 1:
        hints["region_count_K"], hints["hidden_width_d"] = next(iter(sizes))
    return hints


def summarize(shapes):
    by_module, by_parent, index = Counter(), Counter(), defaultdict(set)
    total = buffers = 0
    for name, shape in shapes.items():
        size = prod(shape)
        parts = name.split(".")
        total += size
        by_module[parts[0]] += size
        by_parent['.'.join(parts[:-1]) or '<root>'] += size
        if parts[-1] in BUFFER_NAMES:
            buffers += size
        for i, token in enumerate(parts[:-1]):
            if re.fullmatch(r"0|[1-9][0-9]{0,8}", token):
                index[".".join(parts[:i]) or "<root>"].add(int(token))
    groups = {}
    for name, ids in index.items():
        dense = min(ids) == 0 and max(ids)+1 == len(ids)
        groups[name] = {"indices": sorted(ids), "distinct_indices": len(ids),
                        "depth_if_one_block_per_index": len(ids) if dense else None}
    return dict(shape_sha256=fingerprint(shapes), tensor_count=len(shapes),
                state_elements=total, probable_buffer_elements=buffers,
                parameter_elements_estimate=total-buffers, verified_trainable_parameters=None,
                elements_by_first_component=dict(by_module), elements_by_parent=dict(by_parent),
                indexed_groups=groups, hints_if_prism_naming=prism_hints(shapes, groups),
                note="Counts include each key once. Shared tensors and other buffers may "
                     "inflate estimates. Numbered groups are structural hints, not execution traces.")


def compare(shapes, reference):
    common = shapes.keys() & reference.keys()
    changed = {k: {"input": shapes[k], "reference": reference[k]}
               for k in common if shapes[k] != reference[k]}
    return dict(same_names_and_shapes=shapes == reference,
                input_shape_sha256=fingerprint(shapes), reference_shape_sha256=fingerprint(reference),
                matched_count=len(common)-len(changed),
                missing_from_input={k: reference[k] for k in reference.keys()-shapes.keys()},
                extra_in_input={k: shapes[k] for k in shapes.keys()-reference.keys()},
                different_shape=changed,
                state_elements_delta=sum(map(prod, shapes.values())) - sum(map(prod, reference.values())))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="checkpoint or JSON name-to-shape table")
    p.add_argument("--out", required=True, type=Path, help="new directory, never overwritten")
    p.add_argument("--reference", type=Path, help="reference .json shape table or .safetensors")
    p.add_argument("--strip-prefix", default="", help="remove this exact prefix from ALL input keys")
    p.add_argument("--trusted-torch", action="store_true", help="trust the origin of the input PyTorch file")
    p.add_argument("--state-key", help="exact top-level key of the state dictionary in the PyTorch checkpoint")
    a = p.parse_args(argv)
    try:
        shapes, info = read_table(a.input, a.trusted_torch, a.state_key, a.strip_prefix)
        summary = {**info, **summarize(shapes)}
        output = {"shapes.json": shapes, "signature.json": summary}
        if a.reference:
            ref, _ = read_table(a.reference)
            output["comparison.json"] = compare(shapes, ref)
        a.out.mkdir(parents=True, exist_ok=False)
        for name, value in output.items():
            with (a.out / name).open("x", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
                f.write("\n")
    except (ValueError, OSError, RecursionError) as exc:
        p.error(str(exc))
    print("Named tensors", summary["tensor_count"], "| state elements", summary["state_elements"],
          "| estimated parameter elements", summary["parameter_elements_estimate"])
    if a.reference:
        diff = output["comparison.json"]
        print("Matched", diff["matched_count"], "| missing", len(diff["missing_from_input"]),
              "| extra", len(diff["extra_in_input"]), "| shape changes", len(diff["different_shape"]))


if __name__ == "__main__":
    main()
