"""
Similarity between two timesteps of adaptive MFA patch embeddings.

The tensors of an adaptive MFA model differ in size from one timestep to the
next, so patches do not correspond one-to-one across timesteps and the
patch-by-patch distance ||V_a - V_b||_F used in mfa_faiss/patch_similarity.py
does not apply. Instead, the patch embeddings of one tensor in each timestep are
treated as a distribution (an unordered set of vectors) and the two
distributions are compared.

For tensor t of timestep a (and likewise b), with patch embeddings v_i, i = 1..n:
    r     = ||V||_F / sqrt(n)                RMS patch norm (the per-timestep norm)
    mu    = mean_i v_i                       latent mean
    Sigma = mean_i (v_i - mu)(v_i - mu)^T    latent covariance
so that r^2 = ||mu||^2 + tr(Sigma).

Metrics (all symmetric, 0 for identical inputs):
    norm difference |r_a - r_b|
        Lower bound only: by the triangle inequality it can be ~0 for very
        different distributions with similar magnitude. Reported for reference.
    mean distance ||mu_a - mu_b||
        Shift of the average embedding.
    Frechet distance (primary)
        FD = ||mu_a - mu_b||^2 + tr(Sigma_a + Sigma_b - 2 (Sigma_a^1/2 Sigma_b Sigma_a^1/2)^1/2)
        The 2-Wasserstein distance between Gaussians fit to the two
        distributions (the metric behind FID). Compares both location and
        spread/shape. sqrt(FD) is reported in the same units as r.
        Computed from the summaries saved by tensor_norms.py, without
        individual patches.
    Chamfer distance (patch-level check)
        Each patch of a is matched to its nearest patch of b in latent space
        (and vice versa) with a FAISS flat L2 search:
            d(a->b) = mean_{i in a} min_{j in b} ||a_i - b_j||
            chamfer = (d(a->b) + d(b->a)) / 2
        Requires the FAISS indices written by embed_vector_db.py.

Both timesteps must be embedded with the same encoder checkpoint.
By default the last tensor (deepest refinement level) of each timestep is
compared; the tensor indices of the two timesteps need not be equal.
"""

import argparse
import os

import faiss
import numpy as np

from print_tensor_norms import load_tensor_norms
from tensor_patch_data import ROW_COUNT_COL, ROW_START_COL, normalize_tensor_info


def sqrtm_psd(mat):
    """
    Symmetric square root of a symmetric positive semi-definite matrix, via eigendecomposition.
    Small negative eigenvalues from round-off are clipped to zero.
    """
    mat = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(mat)
    evals = np.clip(evals, 0.0, None)
    return (evecs * np.sqrt(evals)) @ evecs.T


def frechet_distance(mu_a, cov_a, mu_b, cov_b):
    """
    Frechet (2-Wasserstein) distance between Gaussians N(mu_a, cov_a) and N(mu_b, cov_b).

    Returns (fd, mean_term, cov_term) with fd = mean_term + cov_term,
    mean_term = ||mu_a - mu_b||^2, cov_term = tr(cov_a + cov_b - 2 (cov_a^1/2 cov_b cov_a^1/2)^1/2).
    """
    diff = mu_a - mu_b
    mean_term = float(diff @ diff)

    sqrt_a = sqrtm_psd(cov_a)
    # tr((cov_a cov_b)^1/2) = tr((cov_a^1/2 cov_b cov_a^1/2)^1/2); the inner matrix is symmetric PSD
    inner = sqrt_a @ cov_b @ sqrt_a
    inner = 0.5 * (inner + inner.T)
    tr_sqrt = float(np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(inner), 0.0, None))))
    cov_term = float(np.trace(cov_a) + np.trace(cov_b) - 2.0 * tr_sqrt)
    # clip round-off; cov_term >= 0 in exact arithmetic
    cov_term = max(cov_term, 0.0)

    return mean_term + cov_term, mean_term, cov_term


def select_tensor_row(tensor_info, tensor_idx):
    """
    Return the row index into tensor_info for the requested tensor index
    (None for the last tensor, i.e., the deepest refinement level in the file).
    """
    if tensor_idx is None:
        return int(np.argmax(tensor_info[:, 1]))
    rows = np.flatnonzero(tensor_info[:, 1] == tensor_idx)
    if rows.size == 0:
        raise ValueError(f"Tensor {tensor_idx} not found; available tensors: {tensor_info[:, 1].tolist()}")
    return int(rows[0])


def load_timestep_summary(timestep, tensor_idx, output_dir):
    """
    Load the per-tensor summary (r, mu, Sigma, patch count) of one timestep from
    the .npz written by tensor_norms.py.
    """
    data = load_tensor_norms(timestep, output_dir)
    if "latent_means" not in data.files or "latent_covs" not in data.files:
        raise ValueError(
            f"{output_dir}/mfa_adaptive_tensor_norms_{timestep}.npz has no latent mean/covariance; "
            f"rerun tensor_norms.py {timestep}"
        )
    tensor_info = normalize_tensor_info(data["tensor_info"])
    row = select_tensor_row(tensor_info, tensor_idx)
    n = int(data["patch_counts"][row])
    if n == 0:
        raise ValueError(f"Timestep {timestep}: tensor {int(tensor_info[row, 1])} has no patches")

    return {
        "timestep": timestep,
        "tensor_idx": int(tensor_info[row, 1]),
        "nctrl": tuple(int(v) for v in tensor_info[row, 2:5]),
        "row_start": int(tensor_info[row, ROW_START_COL]),
        "row_count": int(tensor_info[row, ROW_COUNT_COL]),
        "n_patches": n,
        "rms_patch_norm": float(data["rms_patch_norms"][row]),
        "mu": np.asarray(data["latent_means"][row], dtype=np.float64),
        "cov": np.asarray(data["latent_covs"][row], dtype=np.float64),
    }


def load_tensor_vectors(summary, output_dir):
    """
    Load the patch embeddings of the summarized tensor from the FAISS index written by embed_vector_db.py.
    """
    path = os.path.join(output_dir, f"mfa_adaptive_patch_latents_{summary['timestep']}.index")
    print(f"Loading {path} ...")
    index = faiss.read_index(path)
    start, count = summary["row_start"], summary["row_count"]
    if start + count > index.ntotal:
        raise ValueError(f"{path}: rows [{start}, {start + count}) out of range for {index.ntotal} vectors")
    vectors = index.reconstruct_n(start, count).astype(np.float32, copy=False)

    # consistency check against the summary written by tensor_norms.py
    r = np.linalg.norm(vectors.astype(np.float64)) / np.sqrt(count)
    if not np.isclose(r, summary["rms_patch_norm"], rtol=1e-5):
        raise ValueError(
            f"{path}: RMS patch norm {r} does not match tensor_norms.py value {summary['rms_patch_norm']}; "
            f"rerun tensor_norms.py {summary['timestep']}"
        )
    return vectors


def nearest_neighbor_distances(queries, database, batch_size=65536):
    """
    L2 distance from every query vector to its nearest neighbor in database (exact flat search).
    """
    index = faiss.IndexFlatL2(database.shape[1])
    index.add(database)
    dists = np.empty(queries.shape[0], dtype=np.float64)
    for start in range(0, queries.shape[0], batch_size):
        stop = min(start + batch_size, queries.shape[0])
        _, nn_idx = index.search(queries[start:stop], 1)
        # FAISS computes ||x||^2 + ||y||^2 - 2 x.y in float32, which loses precision for
        # nearby vectors; recompute the exact distance to the found neighbor in float64
        diff = queries[start:stop].astype(np.float64) - database[nn_idx[:, 0]].astype(np.float64)
        dists[start:stop] = np.linalg.norm(diff, axis=1)
    return dists


def chamfer_distance(vectors_a, vectors_b):
    """
    Symmetric Chamfer distance between two sets of vectors.

    Returns (chamfer, d_ab, d_ba, nn_ab, nn_ba) where d_ab = mean nearest-neighbor
    distance from a to b, chamfer = (d_ab + d_ba) / 2, and nn_ab, nn_ba are the
    per-patch nearest-neighbor distances.
    """
    nn_ab = nearest_neighbor_distances(vectors_a, vectors_b)
    nn_ba = nearest_neighbor_distances(vectors_b, vectors_a)
    d_ab = float(nn_ab.mean())
    d_ba = float(nn_ba.mean())
    return 0.5 * (d_ab + d_ba), d_ab, d_ba, nn_ab, nn_ba


def compute_timestep_similarity(timestep_a, timestep_b, tensor_idx=None, output_dir="output", chamfer=True):
    """
    Compute all similarity metrics between two timesteps and save them to
    output_dir/mfa_adaptive_timestep_similarity_<a>_<b>.npz.

    Returns a dict of the metrics.
    """
    sa = load_timestep_summary(timestep_a, tensor_idx, output_dir)
    sb = load_timestep_summary(timestep_b, tensor_idx, output_dir)
    if sa["mu"].shape != sb["mu"].shape:
        raise ValueError(f"Latent dimension mismatch: {sa['mu'].shape[0]} vs {sb['mu'].shape[0]}")

    print(f"\nTimestep similarity: {timestep_a} vs {timestep_b}, latent dimension {sa['mu'].shape[0]}")
    for s in (sa, sb):
        nx, ny, nz = s["nctrl"]
        print(f"  timestep {s['timestep']:>6}: tensor {s['tensor_idx']}, nctrl_pts {nx}x{ny}x{nz}, "
              f"{s['n_patches']} patches, r={s['rms_patch_norm']:.6f}")
    if sa["tensor_idx"] != sb["tensor_idx"]:
        print("  Note: tensor indices differ (different refinement depths)")

    norm_diff = abs(sa["rms_patch_norm"] - sb["rms_patch_norm"])
    mean_dist = float(np.linalg.norm(sa["mu"] - sb["mu"]))
    fd, fd_mean, fd_cov = frechet_distance(sa["mu"], sa["cov"], sb["mu"], sb["cov"])

    results = {
        "timestep_a": str(timestep_a),
        "timestep_b": str(timestep_b),
        "tensor_idx_a": sa["tensor_idx"],
        "tensor_idx_b": sb["tensor_idx"],
        "n_patches_a": sa["n_patches"],
        "n_patches_b": sb["n_patches"],
        "rms_patch_norm_a": sa["rms_patch_norm"],
        "rms_patch_norm_b": sb["rms_patch_norm"],
        "norm_diff": norm_diff,
        "mean_dist": mean_dist,
        "frechet": fd,
        "frechet_sqrt": float(np.sqrt(fd)),
        "frechet_mean_term": fd_mean,
        "frechet_cov_term": fd_cov,
    }

    print("\n  Summary metrics (no individual patches):")
    print(f"    |r_a - r_b|              = {norm_diff:.6f}   (lower bound only)")
    print(f"    ||mu_a - mu_b||          = {mean_dist:.6f}")
    print(f"    Frechet distance FD      = {fd:.6f}   (mean term {fd_mean:.6f} + covariance term {fd_cov:.6f})")
    print(f"    sqrt(FD)                 = {np.sqrt(fd):.6f}   (primary metric, same units as r)")

    if chamfer:
        vectors_a = load_tensor_vectors(sa, output_dir)
        vectors_b = load_tensor_vectors(sb, output_dir)
        ch, d_ab, d_ba, nn_ab, nn_ba = chamfer_distance(vectors_a, vectors_b)
        results.update({
            "chamfer": ch,
            "chamfer_ab": d_ab,
            "chamfer_ba": d_ba,
            "nn_dist_ab": nn_ab,
            "nn_dist_ba": nn_ba,
        })
        print("\n  Patch-level metric (FAISS nearest-neighbor search):")
        print(f"    mean NN distance a->b    = {d_ab:.6f}   (median {np.median(nn_ab):.6f}, max {nn_ab.max():.6f})")
        print(f"    mean NN distance b->a    = {d_ba:.6f}   (median {np.median(nn_ba):.6f}, max {nn_ba.max():.6f})")
        print(f"    Chamfer distance         = {ch:.6f}")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"mfa_adaptive_timestep_similarity_{timestep_a}_{timestep_b}.npz")
    np.savez(out_path, **results)
    print(f"\nSaved metrics to {out_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute similarity metrics (norm difference, mean distance, Frechet, Chamfer) "
                    "between the patch embeddings of two timesteps of adaptive MFA models"
    )
    parser.add_argument("timestep_a", help="First timestep")
    parser.add_argument("timestep_b", help="Second timestep")
    parser.add_argument(
        "--tensor",
        type=int,
        default=None,
        help="tensor index to compare in both timesteps (default: last tensor of each timestep)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="directory containing embed_vector_db.py and tensor_norms.py outputs (default: output)",
    )
    parser.add_argument(
        "--skip-chamfer",
        action="store_true",
        help="skip the Chamfer distance (does not read the FAISS indices)",
    )
    args = parser.parse_args()

    compute_timestep_similarity(
        args.timestep_a,
        args.timestep_b,
        tensor_idx=args.tensor,
        output_dir=args.output_dir,
        chamfer=not args.skip_chamfer,
    )
