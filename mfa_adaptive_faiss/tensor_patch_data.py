"""
Control-point patch extraction for adaptively encoded MFA models.

An adaptive MFA model contains multiple hierarchical tensor products of
different sizes. Each tensor is patched independently, exactly as the single
tensor of a fixed encoding is patched in mfa_faiss/patch_data.py, and every
patch is tagged with its parent tensor index (position in tmesh.tensor_prods).

Patches containing any non-finite (NaN or inf) control point are dropped and
counted; the bounds of the remaining patches keep their true positions.
"""

import numpy as np

# columns of the per-patch metadata (patch bounds) array
PATCH_BOUNDS_COLUMNS = ("gid", "tensor_idx", "ix_min", "iy_min", "iz_min", "ix_max", "iy_max", "iz_max")

# columns of the per-tensor metadata array
# npx, npy, npz: patches per axis before dropping; row_count: patches kept (rows in the index);
# n_dropped: patches dropped because they contain non-finite control points
TENSOR_INFO_COLUMNS = (
    "gid", "tensor_idx", "nx", "ny", "nz", "npx", "npy", "npz", "row_start", "row_count", "n_dropped"
)
ROW_START_COL = TENSOR_INFO_COLUMNS.index("row_start")
ROW_COUNT_COL = TENSOR_INFO_COLUMNS.index("row_count")
N_DROPPED_COL = TENSOR_INFO_COLUMNS.index("n_dropped")


def normalize_tensor_info(tensor_info):
    """
    Validate a loaded tensor info array and return it with all TENSOR_INFO_COLUMNS.
    Older files without the n_dropped column get n_dropped = 0.
    """
    tensor_info = np.asarray(tensor_info, dtype=np.int64)
    if tensor_info.ndim == 2 and tensor_info.shape[1] == N_DROPPED_COL:
        tensor_info = np.hstack([tensor_info, np.zeros((tensor_info.shape[0], 1), dtype=np.int64)])
    if tensor_info.ndim != 2 or tensor_info.shape[1] != len(TENSOR_INFO_COLUMNS):
        raise ValueError(
            f"Expected tensor info with shape (n_tensors, {len(TENSOR_INFO_COLUMNS)}), got {tensor_info.shape}"
        )
    return tensor_info


def tensor_ctrl_grid(tensor, tensor_idx):
    """
    Return the scalar control points of one tensor product as an (nx, ny, nz) grid.
    """
    nctrl = np.asarray(tensor.nctrl_pts, dtype=np.int64)
    if nctrl.shape[0] != 3:
        raise ValueError(f"Tensor {tensor_idx}: expected 3D control-point lattice, got shape {nctrl.shape}")

    ctrl_pts = np.asarray(tensor.ctrl_pts, dtype=np.float32)
    if ctrl_pts.ndim != 2 or ctrl_pts.shape[1] != 1:
        raise ValueError(
            f"Tensor {tensor_idx}: expected scalar control points with shape (N, 1), got {ctrl_pts.shape}"
        )

    expected_nctrl = int(np.prod(nctrl))
    if ctrl_pts.shape[0] != expected_nctrl:
        raise ValueError(
            f"Tensor {tensor_idx}: control point count mismatch: got {ctrl_pts.shape[0]}, expected {expected_nctrl}"
        )

    nx, ny, nz = (int(nctrl[0]), int(nctrl[1]), int(nctrl[2]))

    # MFA linearizes control points with x fastest, then y, then z
    # this is Fortran order, hence order="F"
    return ctrl_pts[:, 0].reshape((nx, ny, nz), order="F")


def extract_tensor_patches(tensor, gid, tensor_idx, patch_x, patch_y, patch_z):
    """
    Extract overlapping patches of control points from one tensor product.

    Returns (patch_vectors, patch_bounds, nctrl, n_patches, n_dropped) where
    nctrl and n_patches are (x, y, z) tuples, n_patches counts patches before
    dropping, and n_dropped is the number of patches dropped because they
    contain non-finite control points. Returns empty arrays if the tensor is
    smaller than the patch size in any dimension.
    """
    grid = tensor_ctrl_grid(tensor, tensor_idx)
    nx, ny, nz = grid.shape
    patch_dim = patch_x * patch_y * patch_z

    if nx < patch_x or ny < patch_y or nz < patch_z:
        print(
            f"Warning: block gid={gid} tensor {tensor_idx}: control-point lattice ({nx}, {ny}, {nz}) "
            f"smaller than patch size ({patch_x}, {patch_y}, {patch_z}); skipping"
        )
        return (
            np.empty((0, patch_dim), dtype=np.float32),
            np.empty((0, len(PATCH_BOUNDS_COLUMNS)), dtype=np.int64),
            (nx, ny, nz),
            (0, 0, 0),
            0,
        )

    # adjacent patches share one layer of control points
    stride_x = patch_x - 1
    stride_y = patch_y - 1
    stride_z = patch_z - 1
    n_patches_x = (nx - patch_x) // stride_x + 1
    n_patches_y = (ny - patch_y) // stride_y + 1
    n_patches_z = (nz - patch_z) // stride_z + 1
    n_patches_total = n_patches_x * n_patches_y * n_patches_z

    patch_vectors = np.empty((n_patches_total, patch_dim), dtype=np.float32)
    patch_bounds = np.empty((n_patches_total, len(PATCH_BOUNDS_COLUMNS)), dtype=np.int64)

    patch_idx = 0
    for px in range(n_patches_x):
        ix_start = px * stride_x
        for py in range(n_patches_y):
            iy_start = py * stride_y
            for pz in range(n_patches_z):
                iz_start = pz * stride_z
                patch_vectors[patch_idx] = grid[
                    ix_start:ix_start + patch_x,
                    iy_start:iy_start + patch_y,
                    iz_start:iz_start + patch_z,
                ].ravel()
                patch_bounds[patch_idx] = [
                    gid,
                    tensor_idx,
                    ix_start,
                    iy_start,
                    iz_start,
                    ix_start + patch_x - 1,
                    iy_start + patch_y - 1,
                    iz_start + patch_z - 1,
                ]
                patch_idx += 1

    # drop patches containing non-finite control points
    finite = np.isfinite(patch_vectors).all(axis=1)
    n_dropped = int(n_patches_total - np.count_nonzero(finite))
    if n_dropped:
        print(
            f"Warning: block gid={gid} tensor {tensor_idx}: dropping {n_dropped} of {n_patches_total} patches "
            f"containing non-finite control points ({int(np.count_nonzero(~np.isfinite(grid)))} non-finite control points)"
        )
        patch_vectors = patch_vectors[finite]
        patch_bounds = patch_bounds[finite]

    return patch_vectors, patch_bounds, (nx, ny, nz), (n_patches_x, n_patches_y, n_patches_z), n_dropped


def parse_tensor_selection(value):
    """
    Parse a --tensor command line value: "last" (default, deepest refinement
    level), "all", or an integer tensor index (negative counts from the end).
    Returns None for "all", otherwise an int.
    """
    if value == "all":
        return None
    if value == "last":
        return -1
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"Invalid tensor selection {value!r}; expected 'last', 'all', or an integer index")


def select_tensor_indices(n_tensors, tensor_sel):
    """
    Resolve a tensor selection (None for all, or an int index, negative counts
    from the end) to a list of non-negative tensor indices.
    """
    if tensor_sel is None:
        return list(range(n_tensors))
    idx = tensor_sel + n_tensors if tensor_sel < 0 else tensor_sel
    if not 0 <= idx < n_tensors:
        raise ValueError(f"Tensor index {tensor_sel} out of range for {n_tensors} tensors")
    return [idx]


def extract_block_patches(block, cp, patch_x, patch_y, patch_z, row_offset=0, tensor_sel=None):
    """
    Extract patches from the tensor products of the science variable of one block.

    tensor_sel selects the tensors: None for all tensors, or an int tensor index
    (negative counts from the end, eg. -1 for the last, deepest-level tensor).
    The tensor_idx stored in patch bounds and tensor info is always the true
    (non-negative) position in tmesh.tensor_prods.

    row_offset is the number of patch rows already collected from previous
    blocks, so that row_start in the tensor info refers to the global row in
    the stacked arrays / FAISS index.

    Returns (patch_vectors, patch_bounds, tensor_info), with one tensor info
    row per selected tensor.
    """
    model = block.mfa_model()
    var_model = model.var(0)
    tensors = var_model.tmesh.tensor_prods
    gid = cp.gid()
    tensor_indices = select_tensor_indices(len(tensors), tensor_sel)

    all_vectors = []
    all_bounds = []
    tensor_info = np.empty((len(tensor_indices), len(TENSOR_INFO_COLUMNS)), dtype=np.int64)

    row_start = row_offset
    for i, tensor_idx in enumerate(tensor_indices):
        vectors, bounds, (nx, ny, nz), (npx, npy, npz), n_dropped = extract_tensor_patches(
            tensors[tensor_idx], gid, tensor_idx, patch_x, patch_y, patch_z
        )
        row_count = vectors.shape[0]
        tensor_info[i] = [gid, tensor_idx, nx, ny, nz, npx, npy, npz, row_start, row_count, n_dropped]
        all_vectors.append(vectors)
        all_bounds.append(bounds)
        print(
            f"Block gid={gid} tensor {tensor_idx}: nctrl_pts=({nx}, {ny}, {nz}), "
            f"patches per axis=({npx}, {npy}, {npz}), patches={row_count}, dropped={n_dropped}, "
            f"rows=[{row_start}, {row_start + row_count})"
        )
        row_start += row_count

    patch_vectors = np.vstack(all_vectors)
    patch_bounds = np.vstack(all_bounds)
    print(
        f"Block gid={gid}: {len(tensor_indices)} of {len(tensors)} tensors, total patches={patch_vectors.shape[0]}, "
        f"dropped={int(tensor_info[:, N_DROPPED_COL].sum())}"
    )

    return patch_vectors, patch_bounds, tensor_info
