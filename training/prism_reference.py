"""PRISM-GNN v2. The equations define the interfaces between modules.
See configs/architectures.json for the alternative hidden-layer widths.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

EPS = 1e-8

def settings(name=None):
    path = Path(__file__).resolve().parents[1] / "configs" / "architectures.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    name = name or data["default"]
    if name not in data["profiles"]:
        raise ValueError(f"Unknown profile {name}")
    w = data["profiles"][name]
    for key, values in w.items():
        dims = [values] if key in ("morphology_depth", "gate_width") else values
        if not isinstance(dims, list) or any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError(f"Invalid {name}.{key}")
    return {"profile": name, "widths": w, "options": data["options"]}


def mlp(n, widths, out, dropout=0.0):
    """Hidden widths only. Empty widths recover a single affine map."""
    layers = []
    for w in widths:
        layers.extend((nn.Linear(n, w), nn.GELU()))
        n = w
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(n, out))
    return nn.Sequential(*layers) if len(layers)>1 else layers[0]


def gather(x, ids):
    rows = torch.arange(x.shape[0], device=x.device)[:, None, None]
    return x[rows, ids]


def unit_rows(x):
    return x / (x.sum(dim=-1, keepdim=True) + EPS)


@torch.no_grad()
def knn(x, k, attrs=None, block_size=256):
    """Exact blocked search, excluding the center point."""
    if x.size(1) <= k:
        raise ValueError("Point count must exceed neighborhood size")
    result = []
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        for s in range(0, x.size(1), block_size):
            block = slice(s, s + block_size)
            dist = torch.cdist(x[:, block], x).square()
            if attrs is not None:
                n, curv, h, c = attrs
                dot = n[:, block] @ n.transpose(1, 2)
                dif = (curv[:, block] - curv.transpose(1, 2)).abs()
                dist = c["alpha_p"] * dist + c["alpha_n"] * (1 - dot.abs()) + c["alpha_kappa"] * dif
                dist.add_(torch.cdist(h[:, block].float(), h.float()).square(), alpha=c["alpha_h"])
            j = torch.arange(dist.size(1), device=x.device)
            dist[:, j, s + j] = float("inf")
            result.append(dist.topk(k, dim=2, largest=False).indices)
    return torch.cat(result, 1)


@torch.no_grad()
def frame(x, normal, sigma=None, k0=16):
    """Use the k0-th neighbor distance as local Gaussian width."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        near = gather(x, knn(x, k0))
        d2 = (near - x[:, :, None]).square().sum(-1, keepdim=True)
        scale_sq = d2.amax(2, keepdim=True).clamp_min(EPS**2) if sigma is None else sigma**2
        weights = (-0.5 * d2 / scale_sq).softmax(2)
        local = near - (weights * near).sum(2, keepdim=True)
        cov = local.transpose(2, 3) @ (weights * local)
        _, v = torch.linalg.eigh(cov)
        n, tangent = v[..., 0], v[..., 2]
        n = torch.where((n * normal).sum(-1, keepdim=True) < 0, -n, n)
        largest = tangent.abs().argmax(-1, keepdim=True)
        tangent = torch.where(tangent.gather(-1, largest) < 0, -tangent, tangent)
        return torch.stack((tangent, torch.linalg.cross(n, tangent, dim=-1), n), -1)


class Morphology(nn.Module):
    """Eqs. hybrid_distance to point_update. No B*N*k*(2d+6) global edge buffer."""
    def __init__(self, d, w, chunk):
        super().__init__()
        self.score = mlp(2*d+6, w["score"], 1)
        self.message = mlp(2*d+6, w["message"], d)
        self.update = mlp(2*d, w["update"], d)
        self.norm = nn.LayerNorm(d)
        self.chunk = chunk

    def forward(self, x, normal, curvature, axes, h, spec):
        ids = knn(x, spec["point_k"], (normal, curvature, h, spec["hybrid_distance"]), self.chunk)
        chunks = []
        for s in range(0, x.size(1), self.chunk):
            i = slice(s, s+self.chunk)
            j = ids[:, i]
            dp = gather(x, j) - x[:, i, None]
            with torch.autocast(device_type=x.device.type, enabled=False):
                geo = torch.cat((dp @ axes[:, i], dp.norm(dim=-1, keepdim=True),
                                 (gather(normal, j)*normal[:, i, None]).sum(-1, keepdim=True),
                                 gather(curvature, j)-curvature[:, i, None]), -1)
            diff = gather(h, j) - h[:, i, None]
            edges = torch.cat((h[:, i, None].expand_as(diff), diff, geo), -1)
            weights = self.score(edges).float().softmax(2)
            chunks.append((weights*self.message(edges)).sum(2))
        agg = torch.cat(chunks, 1)
        return self.norm(h + self.update(torch.cat((h, agg), -1)))


def sparsemax(scores):
    """Euclidean projection of every row onto the probability simplex."""
    z = scores.float() - scores.float().amax(-1, keepdim=True)
    ordered = z.sort(dim=-1, descending=True).values
    css = ordered.cumsum(-1) - 1
    rank = torch.arange(1, z.size(-1)+1, device=z.device)
    count = (ordered * rank > css).sum(-1, keepdim=True).clamp_min(1)
    tau = css.gather(-1, count-1) / count
    return (z - tau).clamp_min(0)


def pairs(r):
    return r[:, :, None].expand(-1, -1, r.size(1), -1), r[:, None].expand(-1, r.size(1), -1, -1)


class Interaction(nn.Module):
    """Each iteration learns a fresh assignment from current points."""
    def __init__(self, spec, w, opt):
        super().__init__()
        self.spec = spec
        self.active_only = opt["active_edges_only"]
        self.self_loops = opt["self_loops"]
        d = spec["hidden_dim"]
        self.prototype = nn.Parameter(torch.randn(spec["latent_regions"], d) * 0.02)
        self.query = nn.Linear(d, d, bias=False)
        self.position = nn.Linear(3, 3, bias=False)
        nn.init.eye_(self.position.weight)
        self.encode = mlp(2*d+3, w["region_encoder"], d)
        self.sim = nn.Linear(d, d, bias=False)
        self.message = mlp(3*d+4, w["region_message"], d)
        self.norm_r = nn.LayerNorm(d)
        # phi_b first layer applied as three affine terms to avoid B*N*K*3d.
        self.b = nn.Linear(3*d, w["gate_width"])
        self.b_out = nn.Linear(w["gate_width"], 1)
        self.gate = nn.Linear(2*d, d)
        self.context = mlp(d, w["context"], d)
        self.norm_p = nn.LayerNorm(d)

    def forward(self, x, h, anchors, prior, region_prior):
        p = self.spec
        u = self.query(h) @ self.prototype.T / math.sqrt(h.shape[-1])
        disp = self.position(x).float()[:, :, None] - anchors[:, None]
        u = u.float() - p["eta_s"] * disp.square().sum(-1)
        if prior is not None:
            u = u + p["beta"] * torch.log(prior + EPS)
        s = (u / p["temperature"]).softmax(-1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            prop = unit_rows(s.transpose(1, 2))
            mu, avg = prop @ x, prop @ h.float()
            # Equivalent weighted second moment, avoiding B*N*K*d.
            var = (prop @ h.float().square() - avg.square() * (2 - prop.sum(-1, keepdim=True))).clamp_min(0)
        r = self.encode(torch.cat((avg, var, mu), -1))
        rel = mu[:, None] - mu[:, :, None]
        z = p["alpha_geo"] * torch.exp(-rel.square().sum(-1)/(2*p["sigma_R"]**2))
        v = self.sim(r).float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            length = v.norm(dim=-1, keepdim=True)
            z = z + p["alpha_feat"] * (v @ v.transpose(1, 2)) / (length @ length.transpose(1, 2) + EPS)
        if region_prior is not None:
            z = z + p["alpha_pri"] * region_prior
        if not self.self_loops:
            if z.shape[-1] < 2:
                raise ValueError("Cannot mask the only region")
            eye = torch.eye(z.shape[-1], dtype=torch.bool, device=z.device)
            z = z.masked_fill(eye, -torch.inf)
        adj = sparsemax(z)
        # Feature difference occurs directly and inside g_R.
        if self.active_only:
            bi, row, col = (adj > 0).nonzero(as_tuple=True)
            src = r[bi, row]
            diff = r[bi, col] - src
            delta = rel[bi, row, col]
            pair = torch.cat((src, diff, delta, delta.norm(dim=-1,keepdim=True), diff), -1)
            msg = self.message(pair).float() * adj[bi, row, col, None]
            agg = msg.new_zeros((r.shape[0]*r.shape[1], r.shape[2]))
            agg = agg.index_add(0, bi*r.shape[1]+row, msg).view_as(r)
        else:
            a, b = pairs(r)
            pair = torch.cat((a, b-a, rel, rel.norm(dim=-1, keepdim=True), b-a), -1)
            agg = (adj[..., None]*self.message(pair)).sum(2)
        r = self.norm_r(r + agg)
        wh, wr, wd = self.b.weight.chunk(3, dim=1)
        gate_h = F.linear(h, wh+wd, self.b.bias)[:, :, None]
        gate_r = F.linear(r, wr-wd)[:, None]
        gate = self.b_out(F.gelu(gate_h + gate_r)).squeeze(-1)
        ctx = unit_rows(s * gate.float().sigmoid()) @ r
        balance = self.gate(torch.cat((h, ctx), -1)).sigmoid()
        h = self.norm_p(balance * h + (1-balance) * self.context(ctx))
        return h, r, s, adj


class Condition(nn.Module):
    """Variable tokens and modulation run after the last interaction."""
    def __init__(self, d, schema, setting, w):
        super().__init__()
        expected = {"pre": ["duration_pre", "age_pre", "age_onset", "freq_pre", "lesion_side", "sex"],
                    "full": ["duration_full", "age_surgery", "surgery_location", "pathology_group",
                             "age_onset", "freq_full", "lesion_side", "sex"]}
        if not schema or schema["setting"] != setting or schema["fields"] != expected[setting]:
            raise ValueError("Need the corresponding fitted clinical schema in its declared field order")
        specs = [schema["parameters"][key] for key in schema["fields"]]
        self.value = nn.ModuleList([nn.Embedding(len(a["vocabulary"])+2, d)
                                    if a["kind"] == "categorical" else nn.Linear(1, d) for a in specs])
        self.kind = nn.Parameter(torch.randn(len(specs), d)*0.02)
        self.observation = nn.Embedding(2, d)
        self.importance = nn.Linear(d, 1, bias=False)
        self.q, self.k, self.v = [nn.Linear(d, d, bias=False) for _ in range(3)]
        self.mod = mlp(d, w["modulation"], 2*d)
        self.rel = mlp(3*d, w["relation"], 1)
        self.message = mlp(2*d, w["conditioned_message"], d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, r, adj, clinical, observed):
        if tuple(clinical.shape) != (r.size(0), len(self.value)) or clinical.shape != observed.shape:
            raise ValueError("Clinical rows and observed indicators must match the fitted schema")
        if not torch.all((observed == 0) | (observed == 1)):
            raise ValueError("Observed indicators must be binary")
        x = clinical.float().masked_fill(observed == 0, 0)
        u = torch.stack([op(x[:, i].long()) if isinstance(op, nn.Embedding)
                         else op(x[:, i:i+1]) for i, op in enumerate(self.value)], 1)
        u = u + self.kind + self.observation(observed.long())
        pi = self.importance(u).float().softmax(1)
        z = (pi * u).sum(1)
        score = self.q(r) @ self.k(u).transpose(1, 2) / math.sqrt(r.size(-1))
        context = score.float().softmax(-1) @ self.v(u)
        scale, shift = self.mod(context).chunk(2, dim=-1)
        r = self.norm1((1 + scale) * r + shift)
        a, b = pairs(r)
        raw = self.rel(torch.cat((a, b, z[:, None, None].expand_as(a)), -1))
        gated = unit_rows(adj * raw.squeeze(-1).float().sigmoid())
        msg = self.message(torch.cat((a, b-a), -1))
        return self.norm2(r + (gated[..., None] * msg).sum(2)), z, pi.squeeze(-1), gated


class Evidence(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d, bias=False), nn.Tanh(), nn.Linear(d, 1, bias=False))

    def forward(self, x):
        weight = self.score(x).float().softmax(1)
        return (weight * x).sum(1), weight.squeeze(-1)


class PrismReference(nn.Module):
    def __init__(self, cfg, clinical_schema=None, profile=None):
        super().__init__()
        self.task = cfg["task"]
        self.sigma = cfg["implementation_options"].get("sigma_p_override")
        if self.sigma is not None and (not math.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError("sigma_p_override must be finite and positive")
        self.method = cfg["method"]
        if self.method not in {"prism_g", "prism_gp", "prism_m"}:
            raise ValueError("This module implements PRISM variants only")
        self.assisted = self.method != "prism_g"
        self.spec = p = dict(cfg["model_settings"])
        for key in ("alpha_geo", "alpha_feat"):
            if key not in p:
                p[key] = cfg["implementation_options"][key]
        if p["external_prior"] != self.assisted or p["interaction_stages"] < 1:
            raise ValueError("Inconsistent protocol or unsupported ablation")
        d, c = p["hidden_dim"], cfg["n_classes"]
        arch = settings(profile) if profile else cfg.get("architecture") or settings()
        w, opt = arch["widths"], arch["options"]
        self.architecture = arch
        self.morphology_normal = opt.get("morphology_normal","frame")
        if self.morphology_normal not in ("frame","input"):
            raise ValueError("morphology_normal must be frame or input")
        self.k0 = opt["local_frame_neighbors"]
        self.anchor_mix = opt["initial_centroid_fraction"]
        if not 0 <= self.anchor_mix <= 1 or self.k0 < 3 or opt["morphology_chunk"] <= 0:
            raise ValueError("Invalid frame, anchor or block params")
        self.stem = nn.Sequential(mlp(3 if self.task == "scanobjectnn" else 7, w["stem"], d),
                                  nn.LayerNorm(d), nn.GELU())
        self.layers = nn.ModuleList(Morphology(d,w,opt["morphology_chunk"])
                                    for _ in range(w["morphology_depth"]))
        self.stages = nn.ModuleList(Interaction(p,w,opt) for _ in range(p["interaction_stages"]))
        self.condition = Condition(d,clinical_schema,cfg["setting"],w) if self.method == "prism_m" else None
        self.point, self.region = Evidence(d), Evidence(d)
        self.point_head = mlp(d, w["aux_head"], c)
        self.region_head = mlp(d, w["aux_head"], c)
        branches = 3 if self.condition is not None else 2
        self.project = nn.ModuleList(nn.Linear(d,d,bias=False) for _ in range(branches))
        self.blend = mlp(branches*d, w["blend"], branches)
        self.head = mlp(d, w["head"], c, cfg["training"]["classification_head_dropout"])

    def forward(self, batch):
        features = batch["features"].float()
        b, n, channels = features.shape
        k = self.spec["latent_regions"]
        anchors = batch["anchors"].float()
        if anchors.shape != (b,k,3) or channels != (3 if self.task == "scanobjectnn" else 7):
            raise ValueError("Unexpected input feature or anchor dimensions")
        x = features[..., :3]
        attributes = batch["internal_pca"].float() if channels == 3 else features[..., 3:]
        if attributes.shape != (b,n,4):
            raise ValueError("Normals and curvature require four aligned per-point channels")
        normal = F.normalize(attributes[..., :3], dim=-1)
        curvature = attributes[..., 3:]
        if not self.assisted and any(batch.get(t) is not None for t in ("prior","region_prior")):
            raise ValueError("G excludes external anatomical priors. Use geometric anchors.")
        if self.condition is None and any(batch.get(t) is not None for t in ("clinical","observed")):
            raise ValueError("Do not pass clinical data to G or GP")
        prior = batch["prior"].float() if self.assisted else None
        graph = batch.get("region_prior")
        if prior is not None:
            if prior.shape != (b,n,k) or not torch.all((prior >= 0) & (prior <= 1)) or (prior.sum(-1)<=0).any():
                raise ValueError("Expected B x N x K prior confidence in [0,1]")
            if graph is None:
                raise ValueError("GP/M with nonzero alpha_pri require a reviewed region_prior")
            elif graph.shape != (b,k,k) or not torch.isfinite(graph).all():
                raise ValueError("Expected B x K x K region prior")
            else:
                graph = graph.float()
        # Share a single weighted eigendecomposition with preprocessing when supplied.
        if "frames" in batch:
            axes = batch["frames"].float()
            if axes.shape != (b,n,3,3) or not torch.isfinite(axes).all():
                raise ValueError("Expected finite cached frames of shape B x N x 3 x 3")
        else:
            axes = frame(x, normal, self.sigma, self.k0)
        # A mesh normal orients the PCA frame and remains an input
        # attribute. The hybrid metric and edge descriptor use its third axis.
        edge_normal = axes[..., 2] if self.morphology_normal == "frame" else normal
        h = self.stem(features)
        for layer in self.layers:
            h = layer(x, edge_normal, curvature, axes, h, self.spec)
        start = anchors
        if self.task in ("intra", "scanobjectnn"):
            # Geometric initialization only; never used as an atlas prior.
            initial = batch["initial_assignment"].float()
            if initial.shape != (b,n,k):
                raise ValueError("Check geometric initialization")
            start = (1-self.anchor_mix)*anchors + self.anchor_mix* (unit_rows(initial.transpose(1, 2)) @ x)
        for i, stage in enumerate(self.stages):
            h, r, s, adj = stage(x, h, start if i == 0 else anchors, prior, graph)
        extras = {}
        if self.condition is not None:
            r, zc, pi, gated = self.condition(r, adj, batch["clinical"], batch["observed"])
            extras.update(variable_evidence=pi, conditioned_adjacency=gated)
        zp, ap = self.point(h)
        zr, ar = self.region(r)
        vectors = [zp, zr] if self.condition is None else [zp, zr, zc]
        projected = [op(v) for op,v in zip(self.project, vectors)]
        mix = self.blend(torch.cat(projected,-1)).float().softmax(-1)
        fused = (mix[..., None] * torch.stack(projected, 1)).sum(1)
        return dict(logits=self.head(fused), point_logits=self.point_head(zp),
                    region_logits=self.region_head(zr), S=s, adjacency=adj,
                    region_features=r, point_evidence=ap, region_evidence=ar,
                    fusion_weights=mix, **extras)


def build(cfg, clinical_schema=None, profile=None):
    return PrismReference(cfg, clinical_schema, profile)
