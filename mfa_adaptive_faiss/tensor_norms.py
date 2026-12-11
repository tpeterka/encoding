"""
Per-tensor norms of patch embeddings for one timestep of an adaptive MFA model.

Loads the FAISS index and metadata written by embed_vector_db.py. For each
tensor t, the latent vectors of its patches form a matrix V_t of shape
(n_patches_t, latent_dim), and the script computes:

    frobenius_norm      ||V_t||_F = sqrt(sum_i ||v_i||^2)
    rms_patch_norm      ||V_t||_F / sqrt(n_patches_t), comparable across tensors
                        with different patch counts
    per-patch norms     ||v_i|| for every patch (saved for later queries)
    latent mean         mu_t = mean_i v_i, shape (latent_dim,)
    latent covariance   Sigma_t = mean_i (v_i - mu_t)(v_i - mu_t)^T, shape (latent_dim, latent_dim)
                        (population covariance, so rms_patch_norm^2 = ||mu_t||^2 + tr(Sigma_t))

The latent mean and covariance summarize the distribution of patch embeddings
of each tensor; timestep_similarity.py compares two timesteps using these
summaries without going back to individual patches.

n_patches_t counts only the patches kept in the index; patches dropped by
embed_vector_db.py for containing non-finite control points are reported but
not included.
"""

import argparse
import os

import faiss
import numpy as np

from tensor_patch_data import (
    N_DROPPED_COL,
    PATCH_BOUNDS_COLUMNS,
    ROW_COUNT_COL,
    ROW_START_COL,
    normalize_tensor_info,
)


def extract_vectors(index):
    """
    Extract all vectors from a FAISS IndexFlatL2 as a numpy array of shape (n, d).
    """
    return index.reconstruct_n(0, index.ntotal).astype(np.float32, copy=False)


def compute_tensor_norms(timestep, output_dir="output"):
    stem = f"{timestep}"
    index_path = os.path.join(output_dir, f"mfa_adaptive_patch_latents_{stem}.index")
    bounds_path = os.path.join(output_dir, f"mfa_adaptive_patch_ctrl_bounds_{stem}.npy")
    tensor_info_path = os.path.join(output_dir, f"mfa_adaptive_tensor_info_{stem}.npy")

    print(f"Loading {index_path} ...")
    index = faiss.read_index(index_path)
    print(f"Loading {bounds_path} ...")
    bounds = np.load(bounds_path)
    print(f"Loading {tensor_info_path} ...")
    tensor_info = normalize_tensor_info(np.load(tensor_info_path))

    if bounds.ndim != 2 or bounds.shape[1] != len(PATCH_BOUNDS_COLUMNS):
        raise ValueError(f"Expected patch bounds with shape (n, {len(PATCH_BOUNDS_COLUMNS)}), got {bounds.shape}")
    if bounds.shape[0] != index.ntotal:
        raise ValueError(
            f"Patch-bounds row count {bounds.shape[0]} does not match index size {index.ntotal}"
        )
    if int(tensor_info[:, ROW_COUNT_COL].sum()) != index.ntotal:
        raise ValueError("Sum of per-tensor patch counts does not match index size")

    vectors = extract_vectors(index)
    if not np.isfinite(vectors).all():
        bad = int(np.count_nonzero(~np.isfinite(vectors).all(axis=1)))
        raise ValueError(
            f"{bad} vectors in {index_path} contain non-finite values; "
            "rerun embed_vector_db.py to drop patches with non-finite control points"
        )
    patch_norms = np.linalg.norm(vectors, axis=1)

    n_tensors = tensor_info.shape[0]
    frobenius_norms = np.zeros(n_tensors, dtype=np.float64)
    rms_patch_norms = np.zeros(n_tensors, dtype=np.float64)
    patch_counts = tensor_info[:, ROW_COUNT_COL].copy()
    dropped_counts = tensor_info[:, N_DROPPED_COL].copy()
    latent_dim = index.d
    latent_means = np.zeros((n_tensors, latent_dim), dtype=np.float64)
    latent_covs = np.zeros((n_tensors, latent_dim, latent_dim), dtype=np.float64)

    print(f"\nPer-tensor latent norms: timestep {timestep}, {index.ntotal} vectors, dimension {index.d}")
    print(f"  {'gid':>4} {'tensor':>6} {'nctrl_pts':>16} {'patches':>8} {'dropped':>8} {'frobenius':>14} {'rms_patch':>12}")
    for t, row in enumerate(tensor_info):
        gid, tensor_idx, nx, ny, nz = row[:5]
        row_start, row_count, n_dropped = row[ROW_START_COL], row[ROW_COUNT_COL], row[N_DROPPED_COL]
        if row_count > 0:
            rows = slice(row_start, row_start + row_count)
            if not np.all(bounds[rows, 0] == gid) or not np.all(bounds[rows, 1] == tensor_idx):
                raise ValueError(f"Patch bounds rows {row_start}..{row_start + row_count} do not belong to tensor {tensor_idx}")
            frobenius_norms[t] = np.linalg.norm(vectors[rows].astype(np.float64))
            rms_patch_norms[t] = frobenius_norms[t] / np.sqrt(row_count)
            v = vectors[rows].astype(np.float64)
            latent_means[t] = v.mean(axis=0)
            centered = v - latent_means[t]
            latent_covs[t] = centered.T @ centered / row_count
            # sanity: r^2 = ||mu||^2 + tr(Sigma)
            r2 = latent_means[t] @ latent_means[t] + np.trace(latent_covs[t])
            if not np.isclose(r2, rms_patch_norms[t] ** 2, rtol=1e-6):
                raise ValueError(f"Tensor {tensor_idx}: ||mu||^2 + tr(Sigma) = {r2} != rms_patch_norm^2 = {rms_patch_norms[t] ** 2}")
        print(
            f"  {gid:>4} {tensor_idx:>6} {f'{nx}x{ny}x{nz}':>16} {row_count:>8} {n_dropped:>8} "
            f"{frobenius_norms[t]:>14.6f} {rms_patch_norms[t]:>12.6f}"
        )

    total_norm = np.linalg.norm(vectors.astype(np.float64))
    print(f"  Frobenius norm of all vectors: {total_norm:.6f}")

    os.makedirs(output_dir, exist_ok=True)
    output_stem = f"mfa_adaptive_tensor_norms_{stem}"
    norms_path = os.path.join(output_dir, f"{output_stem}.npy")
    metadata_path = os.path.join(output_dir, f"{output_stem}.npz")

    np.save(norms_path, frobenius_norms)
    np.savez(
        metadata_path,
        frobenius_norms=frobenius_norms,
        rms_patch_norms=rms_patch_norms,
        patch_counts=patch_counts,
        dropped_counts=dropped_counts,
        latent_means=latent_means,
        latent_covs=latent_covs,
        patch_norms=patch_norms,
        patch_bounds=bounds,
        tensor_info=tensor_info,
        timestep=np.asarray(timestep),
    )
    print(f"Saved per-tensor Frobenius norms to {norms_path}")
    print(f"Saved metadata to {metadata_path}")

    return frobenius_norms, rms_patch_norms, patch_norms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute per-tensor Frobenius norms of patch embeddings for one timestep"
    )
    parser.add_argument("timestep", help="Timestep")
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory containing FAISS index files (default: output)",
    )
    args = parser.parse_args()

    compute_tensor_norms(args.timestep, output_dir=args.output_dir)
