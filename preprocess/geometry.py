"""Point cloud geometry and augmentation routines independent of PyTorch."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

EPS = 1e-8


def cloud(data, key="xyz"):
    xyz = np.asarray(data[key], dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f"{key} must be a finite, nonempty N×3 array")
    return xyz


def normals(data, n, key="normals"):
    if key not in data:
        return None
    v = cloud(data, key)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    if len(v) != n or (norm <= EPS).any():
        raise ValueError(f"{key}: need one nonzero normal per input vertex")
    return v / norm


def fps(x, n, rng):
    """Euclidean farthest-point sampling, seeded start, no repeated indices."""
    if not 1 <= n <= len(x):
        raise ValueError("FPS count is outside available index range")
    nearest = np.full(len(x), np.inf)
    selected = np.empty(n, dtype=np.int64)
    i = rng.integers(len(x))
    for j in range(n):
        selected[j] = i
        diff = x - x[i]
        np.minimum(nearest, np.einsum("ij,ij->i", diff, diff), out=nearest)
        nearest[i] = -np.inf
        i = nearest.argmax()
    return selected


def quotas(counts, budget=2048, minimum=16):
    """Solve sum(max(minimum, a*count_i))=budget; round using largest remainders."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.sum() < budget or len(counts) * minimum > budget or (counts < minimum).any():
        raise ValueError(f"Cannot allocate {budget} distinct vertices with minimum "
                         f"{minimum} per region. Review region definition / QC.")
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.maximum(counts * mid, minimum).sum() <= budget:
            lo = mid
        else:
            hi = mid
    target = np.maximum(counts * lo, minimum)
    result = np.floor(target).astype(np.int64)
    order = np.argsort(result - target, kind="stable")
    usable = order[result[order] < counts[order]]
    result[usable[:budget - int(result.sum())]] += 1
    if result.sum() != budget or np.any(result > counts):
        raise ValueError("Infeasible quota allocation")
    return result


def sample_hemi(x, method, rng, labels=None):
    if len(x) < 2048:
        raise ValueError("Each hemisphere requires at least 2,048 vertices")
    if method == "uniform":
        return rng.choice(len(x), 2048, replace=False)
    if method == "fps":
        return fps(x, 2048, rng)
    if method != "stratified" or labels is None:
        raise ValueError("Stratified sampling requires labels")
    regions, counts = np.unique(labels, return_counts=True)
    parts = []
    for label, q in zip(regions, quotas(counts)):
        idx = np.flatnonzero(labels == label)
        parts.append(idx[fps(x[idx], q, rng)])
    # Shuffle within each hemisphere so contiguous runs do not encode atlas boundaries.
    return rng.permutation(np.concatenate(parts))


def normalize(x):
    center = x.mean(axis=0)
    y = x - center
    radius = np.linalg.norm(y, axis=1).max()
    if not np.isfinite(radius) or radius <= EPS:
        raise ValueError("Degenerate point cloud")
    return y / (radius + EPS), center, radius + EPS


def local_pca(x, sigma_p=None, k=16):
    """Preserve the original two-output interface."""
    normal, curvature, _ = local_pca_frames(x, sigma_p, k)
    return normal, curvature


def local_pca_frames(x, sigma_p=None, k=16, supplied=None):
    """One Gaussian-weighted PCA for attributes and oriented local frames.

    Repeated coordinates share an eigendecomposition. A nonzero supplied normal
    fixes the sign of the PCA normal and remains the external feature. A zero
    vector denotes a hemisphere without source normals (sample_ideas).
    """
    if sigma_p is not None and (not np.isfinite(sigma_p) or sigma_p <= 0):
        raise ValueError("sigma_p must be finite and positive")
    unique, back = np.unique(x, axis=0, return_inverse=True)
    back = back.ravel()
    if len(unique) <= k:
        raise ValueError(f"Need at least {k + 1} distinct vertices for {k}-neighbor PCA")
    distances, idx = cKDTree(unique).query(unique, k=k + 1, workers=1)
    distances, idx = distances[:, 1:], idx[:, 1:]
    bandwidth = np.maximum(distances[:, -1:], EPS) if sigma_p is None else sigma_p
    scores = -0.5 * (distances / bandwidth) ** 2
    weight = np.exp(scores - scores.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)
    patch = unique[idx]
    patch -= (patch * weight[..., None]).sum(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj,nk->nij", patch, patch, weight)
    values, vectors = np.linalg.eigh(cov)
    values = np.maximum(values, 0.0)
    curvature = values[:, 0] / (values.sum(axis=1) + EPS)
    pca_normal = vectors[:, :, 0]
    radial = np.einsum("ni,ni->n", pca_normal, unique - unique.mean(axis=0))
    normal = np.where(radial[:, None] < 0, -pca_normal, pca_normal)[back]
    if supplied is not None:
        supplied = np.asarray(supplied, dtype=np.float64)
        if supplied.shape != normal.shape or not np.isfinite(supplied).all():
            raise ValueError("Expected aligned finite N×3 source normals")
        lengths = np.linalg.norm(supplied, axis=1)
        use = lengths > EPS
        normal[use] = supplied[use] / lengths[use, None]

    # Same sign choices as the original reference forward pass. The external
    # normal need not be a PCA eigenvector, so it determines orientation only.
    n = pca_normal[back]
    n[np.einsum("ij,ij->i", n, normal) < 0] *= -1
    tangent = vectors[:, :, 2].copy()
    largest = np.argmax(np.abs(tangent), axis=1)
    tangent[tangent[np.arange(len(tangent)), largest] < 0] *= -1
    tangent = tangent[back]
    frames = np.stack((tangent, np.cross(n, tangent), n), axis=-1)
    return normal, curvature[back], frames


def augment(x, rng, is_scan=False, vertical="y"):
    """One training draw. A supplied normal must be multiplied by R.T as well."""
    if is_scan:
        angle = rng.uniform(0., 360.)
        axis = np.eye(3)["xyz".index(vertical)]
        scale, shift = rng.uniform(.8, 1.2), rng.uniform(-.1, .1, 3)
        sd, clip, max_drop = .01, .05, .20
    else:
        angle = rng.uniform(-10., 10.)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        scale, shift = rng.uniform(.9, 1.1), np.zeros(3)
        sd, clip, max_drop = .005, .02, .10
    R = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
    jitter = rng.normal(scale=sd, size=x.shape).clip(-clip, clip)
    return (x @ R.T) * scale + shift + jitter, R, rng.uniform(0., max_drop)


def replacement_indices(n, ratio, rng, hemispheres=False):
    """Replace dropped points with copies of retained points to preserve tensor size."""
    idx = np.arange(n)
    groups = np.split(idx.copy(), 2 if hemispheres else 1)
    for g in groups:
        order = rng.permutation(g)
        num = int(np.floor(len(g) * ratio))
        idx[order[:num]] = rng.choice(order[num:], num, replace=True)
    return idx
