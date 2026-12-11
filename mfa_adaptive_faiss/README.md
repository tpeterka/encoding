# Embedding control points of an adaptive MFA model in a vector database

An adaptively encoded MFA model contains multiple hierarchical tensor products of different sizes.
By default, only the last tensor product (the deepest refinement level) is used for both training and inference.
The tensor is divided into adjacent patches of control points (default 4x4x4), and each patch is
embedded into a latent vector using an autoencoder embedding model trained on the same tensor level.
Vectors are indexed by their parent tensor (the tensor's position in the MFA tensor product list) in addition to
their patch position within that tensor.

All scripts that extract patches accept `--tensor <sel>`, where `<sel>` is `last` (default), `all`, or an integer
tensor index (negative counts from the end). Use the same selection for training and inference.

Typical workflow (details in the sections below):

1. Encode raw data timesteps into adaptive MFA models (`gridded_3d --adaptive 1`).
2. Train the autoencoder on a set of timesteps (`train_patch_autoencoder.py`).
3. Embed each timestep into a FAISS index with the trained checkpoint (`embed_vector_db.py`).
4. Compute per-timestep norms and embedding statistics (`tensor_norms.py`, `timestep_norm.py`).
5. Compare pairs of timesteps (`timestep_similarity.py`).

## Dependencies

Same as `mfa_faiss`; see `../mfa_faiss/README.md`. The autoencoder model and training/inference helpers are imported
from `../mfa_faiss`.

```
cd /path/to/encoding
source ./load-env.sh
source .venv/bin/activate
```

## Encoding Argon bubble data in an adaptive MFA model

Built and run from `mfa_faiss`:

```
cd /path/to/encoding/build/mfa_faiss
./gridded_3d --adaptive 1 -e 1e-2 -f ../../data/argon_bubble/raw/0.bin -g 2 -v 10 -v 10 -v 10
mv approx.mfa ../../data/argon_bubble/mfa/0-adaptive-approx.mfa
```

## Training an autoencoder as the embedding model for adaptive MFA control points

Patches are extracted from the last (deepest-level) tensor of each input file and pooled into one training set.

```
cd /path/to/encoding/mfa_adaptive_faiss
# single file
python3 train_patch_autoencoder.py --infile ../data/argon_bubble/mfa/0-adaptive-approx.mfa
# multiple files
python3 train_patch_autoencoder.py --infile ../data/argon_bubble/mfa/0-adaptive-approx.mfa --infile ../data/argon_bubble/mfa/1-adaptive-approx.mfa --infile ../data/argon_bubble/mfa/119-adaptive-approx.mfa --infile ../data/argon_bubble/mfa/120-adaptive-approx.mfa --infile ../data/argon_bubble/mfa/239-adaptive-approx.mfa --infile ../data/argon_bubble/mfa/240-adaptive-approx.mfa
# every 10th timestep, 0, 10, ..., 240
python3 train_patch_autoencoder.py $(for t in $(seq 0 10 240); do echo --infile ../data/argon_bubble/mfa/$t-adaptive-approx.mfa; done)
```

Other options are the same as in `mfa_faiss` (`--patch-x/y/z`, `--latent-dim`, `--epochs`, `--batch-size`,
`--learning-rate`, ...). With `--tensor all`, the finest tensors dominate the training set; add `--balance-tensors` to
sample each tensor index equally per epoch. The validation loss of the final model is printed per tensor index.

Output of the training is a model checkpoint file in
`output/mfa_adaptive_patch_autoencoder_<px>x<py>x<pz>_<latent_dim>.pt` (with suffix `_tensor<sel>` if `--tensor` is
not `last`; override with `--output-name`). The checkpoint format is the same as in `mfa_faiss`.

## Embedding MFA control points in a vector database

Uses an autoencoder checkpoint with a matching patch size, trained on the same tensor selection.

```
cd /path/to/encoding/mfa_adaptive_faiss
python3 embed_vector_db.py \
  --infile ../data/argon_bubble/mfa/0-adaptive-approx.mfa \
  --encoder-ckpt output/mfa_adaptive_patch_autoencoder_<px>x<py>x<pz>_<latent_dim>.pt
```

Outputs, where `<timestep>` is the leading part of the input file name before the first `-`, e.g. `0` for
`0-adaptive-approx.mfa` (override with `--timestep <label>`):

- `output/mfa_adaptive_patch_latents_<timestep>.index`: FAISS index of all patch embeddings, rows grouped by tensor in tensor order
- `output/mfa_adaptive_patch_ctrl_bounds_<timestep>.npy`: one row per vector,
  `[gid, tensor_idx, ix_min, iy_min, iz_min, ix_max, iy_max, iz_max]`, control-point indices local to the parent tensor
- `output/mfa_adaptive_tensor_info_<timestep>.npy`: one row per selected tensor,
  `[gid, tensor_idx, nx, ny, nz, npx, npy, npz, row_start, row_count, n_dropped]`, where `nx, ny, nz` are the number of
  control points, `npx, npy, npz` the number of patches per axis (before dropping), `row_start, row_count` locate the
  tensor's vectors in the index, and `n_dropped` is the number of patches dropped (see below)

Tensors smaller than the patch size in any dimension are skipped with a warning (`row_count = 0`).

Patches containing any non-finite (NaN or inf) control point are dropped with a warning and counted in `n_dropped`.
The bounds of the remaining patches keep their true positions, so the patch grid of a tensor may have gaps.
Use `check_ctrl_pts.py` (below) to locate non-finite control points.

## Computing per-tensor norms of the patch embeddings in a single timestep

Operates on the tensors stored by `embed_vector_db.py` (by default only the last tensor).
For each tensor t, the patch embeddings form a matrix V_t (one row per patch). Computes the Frobenius norm ||V_t||_F,
the RMS patch norm ||V_t||_F / sqrt(n_patches_t) (comparable across tensors with different patch counts), and the L2 norm
of every patch embedding. n_patches_t counts only the patches kept in the index, not dropped ones.
Also computes the mean mu_t and (population) covariance Sigma_t of the patch embeddings of each tensor, which summarize
the distribution of embeddings and are used by `timestep_similarity.py`. Note r_t^2 = ||mu_t||^2 + tr(Sigma_t).

```
cd /path/to/encoding/mfa_adaptive_faiss
python3 tensor_norms.py <timestep>
```

Outputs:

- `output/mfa_adaptive_tensor_norms_<timestep>.npy`: per-tensor Frobenius norms
- `output/mfa_adaptive_tensor_norms_<timestep>.npz`: `frobenius_norms`, `rms_patch_norms`, `patch_counts`,
  `dropped_counts`, `latent_means`, `latent_covs`, `patch_norms`, `patch_bounds`, `tensor_info`, `timestep`

## Combining per-tensor norms into one norm per timestep

Each tensor's Frobenius norm F_t is first normalized by the square root of its patch count, r_t = F_t / sqrt(n_t), so
that it does not depend on how many patches the tensor has. The normalized norms are then combined in quadrature with
equal weight per tensor: N = sqrt(mean_t r_t^2), which does not depend on the number of tensors. Also prints
sqrt(sum_t r_t^2). Tensors with no patches are excluded. Requires `tensor_norms.py` to have been run for each timestep.

With the default `--tensor last`, each timestep has a single tensor and N is simply the RMS patch norm r of the
deepest-level tensor. With `--tensor all`, N assumes tensor t corresponds to the same refinement level in every
timestep, which does not hold if timesteps have different refinement depths.

```
cd /path/to/encoding/mfa_adaptive_faiss
python3 timestep_norm.py <timestep> [<timestep> ...]
```

## Computing similarity between two timesteps

The tensors differ in size across timesteps, so the patch embeddings of the (by default last) tensor of each
timestep are treated as a distribution and the two distributions are compared. Both timesteps must be embedded with the
same encoder checkpoint, and `tensor_norms.py` must have been run for both.

Metrics:

- `|r_a - r_b|`: difference of RMS patch norms. Only a lower bound on the distance; distributions
  with similar magnitude but different structure give ~0. For reference only.
- `||mu_a - mu_b||`: distance between mean embeddings.
- Frechet distance (primary), `FD = ||mu_a - mu_b||^2 + tr(Sigma_a + Sigma_b - 2 (Sigma_a^1/2 Sigma_b Sigma_a^1/2)^1/2)`:
  the 2-Wasserstein distance between Gaussians fit to the two distributions (as in FID). Compares location and spread.
  `sqrt(FD)` is reported in the same units as r, along with the mean and covariance terms. Computed from mu and Sigma
  only, without individual patches.
- Chamfer distance (patch-level check): each patch is matched to its nearest patch in the other timestep with an exact
  FAISS search; `chamfer = (mean NN dist a->b + mean NN dist b->a) / 2`. Reads the FAISS indices; skip with
  `--skip-chamfer`.

```
cd /path/to/encoding/mfa_adaptive_faiss
python3 timestep_similarity.py <timestep a> <timestep b>
```

`--tensor <idx>` compares the same tensor index in both timesteps instead of the last tensor of each.

Output: `output/mfa_adaptive_timestep_similarity_<a>_<b>.npz` with all scalar metrics (`norm_diff`, `mean_dist`,
`frechet`, `frechet_sqrt`, `frechet_mean_term`, `frechet_cov_term`, `chamfer`, `chamfer_ab`, `chamfer_ba`), the
per-patch nearest-neighbor distances `nn_dist_ab`, `nn_dist_ba`, and the tensor index, patch count, and r of each
timestep.

Interpretation: to show that adjacent timesteps are more similar than distant ones, compare `sqrt(FD)` (and Chamfer as
a patch-level check) of adjacent pairs, e.g. (0, 1), against distant pairs, e.g. (0, 120). `sqrt(FD) >= |r_a - r_b|`
always holds; when the two are nearly equal, the distributions differ mainly in scale rather than in shape or location.

## Diagnostic tools

### Printing the table of per-tensor norms for a timestep

Requires `tensor_norms.py` to have been run for the timestep.

```
cd /path/to/encoding/mfa_adaptive_faiss
python3 print_tensor_norms.py <timestep>
```

### Checking the control points of an adaptive MFA model

For each tensor, prints the number of non-finite (NaN or inf) control points, the index planes along each axis that are
entirely or partly non-finite, the number of patches that `embed_vector_db.py` would drop, and the min, max, mean, and
standard deviation of the finite control points.

```
cd /path/to/encoding/mfa_adaptive_faiss
python3 check_ctrl_pts.py --infile ../data/argon_bubble/mfa/<timestep>-adaptive-approx.mfa
```
