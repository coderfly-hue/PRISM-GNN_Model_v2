"""Inspect the last unconditioned adjacency. Only aggregate counts are exported."""
import torch


@torch.no_grad()
def graph_stats(adj):
    """Average over samples. Row and edge counts are directed, before any clinical conditioning."""
    if adj.ndim != 3 or adj.shape[1] != adj.shape[2] or adj.shape[1] < 2:
        raise ValueError("Expected a batch of square region matrices")
    a = adj.float()
    if not torch.isfinite(a).all() or (a<0).any() or (a.sum(-1)-1).abs().max()>1e-4:
        raise ValueError("Expected nonnegative finite row-normalized matrices")
    b, k, _ = a.shape
    diag = a.diagonal(dim1=-2, dim2=-1)
    off = (a>0) & ~torch.eye(k, device=a.device, dtype=torch.bool)
    return dict(samples=b, regions=k, mean_active_edges=float((a>0).sum())/b,
                mean_offdiag_edges=float(off.sum())/b, density=float((a>0).sum())/(b*k*k),
                offdiag_density=float(off.sum())/(b*k*(k-1)),
                fraction_rows_self_only=float((~off.any(-1)).sum())/(b*k),
                mean_self_mass=float(diag.mean()))
