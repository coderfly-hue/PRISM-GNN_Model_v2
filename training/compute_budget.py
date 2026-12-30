"""IDEAS, one forward pass. Compute analytical MACs from profiles and check the recorded budget.

Run from the project root: python training/compute_budget.py --check
All figures are estimates under the convention in audit/budget.md. No GPU profiling.
"""
import argparse
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N_GRID = (1024, 2048, 4096, 8192)
TARGET = {"G": dict(zip(N_GRID, (1.7, 4.0, 10.2, 29.2))), "M-Full": {4096: 10.6}}
PARAM_M = {"G": 7.6, "M-Full": 8.1}
D, K, POINT_K, STAGES, CLASSES = 128, 32, 16, 2, 2
ACTIVE = round(0.216 * K * K)


@dataclass(frozen=True)
class Cost:
    """Parameter count and coefficients of a*N^2 + b*N + c MACs."""
    p: int = 0
    a: int = 0
    b: int = 0
    c: int = 0

    def __add__(self, v):
        return Cost(self.p+v.p, self.a+v.a, self.b+v.b, self.c+v.c)

    def __mul__(self, n):
        return Cost(self.p*n, self.a*n, self.b*n, self.c*n)

    def macs(self, n):
        return self.a*n*n + self.b*n + self.c


def linear(dims, *, per_point=0, fixed=0, bias=True):
    if not all(type(n) is int and n > 0 for n in dims):
        raise ValueError(f"Invalid layer widths: {dims}")
    w = sum(i*j for i, j in zip(dims, dims[1:]))
    return Cost(w + (sum(dims[1:]) if bias else 0), b=w*per_point, c=w*fixed)


def modules(profile, variant, *, legacy=False, edges=ACTIVE, observed_levels=4):
    """Count both independent auxiliary heads, as defined by the model."""
    if variant not in TARGET or observed_levels < 4 or not K <= edges <= K*K:
        raise ValueError("Check IDEAS variant, four vocabularies and directed edge count")
    d, k, t = D, POINT_K, STAGES
    lp, gate = profile["morphology_depth"], profile["gate_width"]
    E = K*K if legacy else edges
    B = 2 if variant == "G" else 3
    parts = {}

    def mlp(name, start, end, **kw):
        return linear([start, *profile[name], end], **kw)

    # Pairwise distances expressed as dot products. Frame computation is cached in new profiles.
    parts["all_pairs"] = Cost(a=lp*(d+6)+(3 if legacy else 0))
    parts["frame"] = Cost(b=12*k if legacy else 0)
    parts["stem"] = mlp("stem", 7, d, per_point=1) + Cost(2*d)
    parts["edge_score"] = mlp("score", 2*d+6, 1, per_point=k)*lp
    parts["edge_message"] = mlp("message", 2*d+6, d, per_point=k)*lp
    parts["point_update"] = (mlp("update", 2*d, d, per_point=1)+Cost(2*d))*lp
    parts["frame_projection_and_aggregation"] = Cost(b=(9+3+d)*k*lp)
    # Point-to-region assignments and regional messages.
    parts["prototypes_query_position"] = Cost(K*d+d*d+9, b=d*d+9)*t
    parts["regional_encoder_similarity"] = (mlp("region_encoder", 2*d+3, d, fixed=K)
                                            + Cost(d*d, c=K*d*d))*t
    parts["regional_message"] = (mlp("region_message", 3*d+4, d, fixed=E)+Cost(2*d))*t
    # Split first gate affine into one term per point and one per region.
    parts["interaction_gates"] = (Cost(3*d*gate+2*gate+1, b=(d+K)*gate, c=d*gate*K)
                                  + linear([2*d,d], per_point=1))*t
    parts["context"] = (mlp("context", d, d, per_point=1)+Cost(2*d))*t
    parts["regional_aggregation"] = Cost(b=K*(4*d+3), c=(d+1)*K*K+E*d)*t
    # Two independent evidence networks, two independent auxiliary classifiers.
    parts["evidence"] = Cost(2*(d*d+d), b=d*d+2*d, c=K*(d*d+2*d))
    parts["auxiliary_heads"] = mlp("aux_head", d, CLASSES, fixed=1)*2
    parts["fusion"] = Cost(B*d*d, c=B*(d*d+d)) + mlp("blend", B*d, B, fixed=1)
    parts["main_head"] = mlp("head", d, CLASSES, fixed=1)
    if variant == "M-Full":
        # Four continuous features, four categorical vocabularies with two special entries each.
        m = 8
        parts["tokens_attention"] = Cost(d*(8+8+observed_levels+m+2+1)+3*d*d,
                                        c=d*(4+2*m)+d*d*(K+2*m)+2*K*m*d)
        parts["modulation"] = mlp("modulation", d, 2*d, fixed=K)+Cost(4*d)
        parts["conditioned_edges"] = (mlp("relation", 3*d, 1, fixed=K*K)
                                      + mlp("conditioned_message", 2*d, d, fixed=K*K)+Cost(c=K*K*d))
    return parts


def rows(profiles, levels=4, edges=ACTIVE, details=False):
    for name, profile in profiles.items():
        legacy = name == "legacy"
        for variant in TARGET:
            def breakdown(e):
                return modules(profile, variant, legacy=legacy, edges=e, observed_levels=levels)
            parts = breakdown(edges)
            s = sum(parts.values(), Cost())
            low = sum(breakdown(K).values(), Cost())
            high = sum(breakdown(K*K).values(), Cost())
            if details:
                print(name, variant, "module | parameters | MACs at N=4096")
                for key, v in parts.items():
                    print(key, v.p, v.macs(4096))
            for n in N_GRID:
                target = TARGET[variant].get(n)
                mac = s.macs(n)/1e9
                yield dict(profile=name, variant=variant, points=n, parameters=s.p,
                           reference_parameters_M=PARAM_M[variant],
                           active_edges_per_stage=K*K if legacy else edges,
                           pair_a=s.a, point_b=s.b, fixed_c=s.c,
                           estimated_GMAC=f"{mac:.9f}", reference_GFLOPs=target,
                           gap_if_one_MAC_one_FLOP="" if target is None else f"{mac-target:.9f}",
                           min_GMAC=f"{low.macs(n)/1e9:.9f}", max_GMAC=f"{high.macs(n)/1e9:.9f}",
                           two_FLOPs_per_MAC_G=f"{2*mac:.9f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with audit/costs.csv")
    mode.add_argument("--out", type=Path, help="new CSV file")
    p.add_argument("--details", action="store_true", help="show per-module counts at 4096")
    p.add_argument("--observed-levels", type=int, default=4, help="sum of four categorical vocabulary sizes")
    p.add_argument("--edges", type=int, default=ACTIVE, help="active edges per sparse stage, 32..1024")
    args = p.parse_args()
    profiles = json.loads((ROOT/"configs/architectures.json").read_text(encoding="utf-8"))["profiles"]
    profiles = {"legacy": profiles["compact"], **profiles}
    data = list(rows(profiles, args.observed_levels, args.edges, args.details))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            stream.write(buf.getvalue())
    elif args.check:
        if (ROOT/"audit/costs.csv").read_text(encoding="utf-8") != buf.getvalue():
            p.error("analytical estimates differ from audit/costs.csv")
        print("Checked", len(data), "analytical estimates against audit/costs.csv")
    else:
        print(buf.getvalue(), end="")


if __name__ == "__main__":
    main()
