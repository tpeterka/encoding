"""
Train a patch autoencoder over control-point patches of adaptively encoded MFA models.

An adaptive MFA model contains multiple hierarchical tensor products (refinement
levels) of different sizes. By default, patches are extracted only from the last
tensor (the deepest refinement level) of each input file, with the same patching
as embed_vector_db.py (tensor_patch_data.py), and pooled into one training set.
Use --tensor to select a different tensor index or all tensors. The resulting
checkpoint is compatible with embed_vector_db.py, which should be run with the
same --tensor selection.

The model architecture and the training helpers are reused from mfa_faiss.

With --tensor all, the finest tensors dominate the training set because the
number of patches grows quickly with refinement level. --balance-tensors then
samples training batches so that every tensor index contributes equally per
epoch. After training, the validation loss is reported per tensor index.
"""

import argparse
import importlib.util
import os
import sys
import time

import diy
import mfa
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data

from tensor_patch_data import extract_block_patches, parse_tensor_selection

# reuse the model and training helpers from mfa_faiss without duplicating code
# mfa_faiss/train_patch_autoencoder.py has the same module name as this file, so load it under a distinct name
MFA_FAISS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mfa_faiss")
sys.path.append(MFA_FAISS_DIR)
from patch_model import PatchAutoencoder  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "mfa_faiss_train_patch_autoencoder", os.path.join(MFA_FAISS_DIR, "train_patch_autoencoder.py")
)
_mfa_faiss_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mfa_faiss_train)
normalize_patches = _mfa_faiss_train.normalize_patches
run_train_epoch = _mfa_faiss_train.run_train_epoch
run_val_epoch = _mfa_faiss_train.run_val_epoch


def parse_args():
    """
    Parses command line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train autoencoder over control-point patches of all tensors in adaptive MFA models"
    )
    parser.add_argument("--infile", action="append", required=True, help="input adaptive MFA file (repeatable)")
    parser.add_argument("--output-dir", default="output", help="directory for autoencoder checkpoints")
    parser.add_argument(
        "--output-name",
        default=None,
        help="checkpoint file name (default: mfa_adaptive_patch_autoencoder_<px>x<py>x<pz>_<latent_dim>.pt, "
        "with suffix _tensor<sel> if --tensor is not 'last')",
    )
    parser.add_argument("--patch-x", type=int, default=4, help="patch size in x")
    parser.add_argument("--patch-y", type=int, default=4, help="patch size in y")
    parser.add_argument("--patch-z", type=int, default=4, help="patch size in z")
    parser.add_argument("--latent-dim", type=int, default=16, help="latent dimension")
    parser.add_argument("--batch-size", type=int, default=4096, help="batch size")
    parser.add_argument("--epochs", type=int, default=50, help="number of epochs")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="validation fraction")
    parser.add_argument("--num-workers", type=int, default=0, help="number of workers")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--tensor",
        default="last",
        help="tensor(s) to train on: 'last' (default, deepest refinement level), 'all', or an integer tensor index "
        "(negative counts from the end)",
    )
    parser.add_argument(
        "--balance-tensors",
        action="store_true",
        help="with --tensor all, sample training patches so that each tensor index contributes equally per epoch",
    )

    args = parser.parse_args()
    args.tensor_sel = parse_tensor_selection(args.tensor)

    # validate args
    assert args.patch_x >= 2 and args.patch_y >= 2 and args.patch_z >= 2
    assert 0.0 < args.val_fraction and args.val_fraction < 1.0
    assert args.latent_dim >= 1
    assert args.batch_size >= 1
    assert args.epochs >= 1
    assert args.learning_rate > 0

    return args


def load_patches_from_file(infile, patch_x, patch_y, patch_z, tensor_sel=-1):
    """
    Loads patches of control points from the selected tensors of an adaptive MFA file
    (tensor_sel: None for all tensors, or an int index, -1 for the last tensor).

    Returns (patch_vectors, tensor_ids), where tensor_ids[i] is the tensor index
    (position in tmesh.tensor_prods) of patch i. Patches with non-finite control
    points are dropped by extract_block_patches.
    """
    world = diy.mpi.MPIComm()
    master = diy.Master(world)
    assigner = diy.ContiguousAssigner(world.size, -1)

    print(f"Loading MFA blocks from {infile}")
    diy.read_blocks(infile, assigner, master, load=mfa.load_block)

    all_patch_vectors = []
    all_tensor_ids = []

    def collect_block_patches(block, cp):
        patch_vectors, patch_bounds, _ = extract_block_patches(
            block, cp, patch_x, patch_y, patch_z, tensor_sel=tensor_sel
        )
        all_patch_vectors.append(patch_vectors)
        all_tensor_ids.append(patch_bounds[:, 1])       # column 1 is tensor_idx

    master.foreach(collect_block_patches)
    if not all_patch_vectors:
        raise ValueError(f"No blocks were loaded from {infile}")

    patch_vectors = np.vstack(all_patch_vectors).astype(np.float32, copy=False)
    tensor_ids = np.concatenate(all_tensor_ids).astype(np.int64, copy=False)
    if patch_vectors.shape[0] == 0:
        raise ValueError(f"No patches could be extracted from {infile}")

    return patch_vectors, tensor_ids


def collect_training_patches(infiles, patch_x, patch_y, patch_z, tensor_sel=-1):
    """
    Collects patches of the selected tensors of all input files for training.

    Returns (patch_vectors, tensor_ids).
    """
    all_patches = []
    all_tensor_ids = []
    for f in infiles:
        patches, tensor_ids = load_patches_from_file(f, patch_x, patch_y, patch_z, tensor_sel)
        all_patches.append(patches)
        all_tensor_ids.append(tensor_ids)

    if not all_patches:
        raise ValueError("all_patches is empty")

    return (
        np.vstack(all_patches).astype(np.float32, copy=False),
        np.concatenate(all_tensor_ids),
    )


def split_indices(n_samples, val_fraction, seed):
    """
    Shuffle sample indices and split them into (train_indices, val_indices).
    """
    if n_samples < 2:
        raise ValueError("n_samples is too small to split into training and validation")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    n_val = max(1, int(n_samples * val_fraction))
    if n_val >= n_samples:
        n_val = n_samples - 1
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    assert val_indices.size > 0 and train_indices.size > 0        # sanity

    return train_indices, val_indices


def build_dataloaders(norm_patches, tensor_ids, train_indices, val_indices, batch_size, num_workers,
                      balance_tensors, seed):
    """
    Build training and validation dataloaders.

    With balance_tensors, the training loader draws len(train_indices) samples per
    epoch with replacement, with weights inversely proportional to the number of
    training patches of each tensor index, so that each tensor index is drawn
    equally often on average.
    """
    train_dataset = torch.utils.data.TensorDataset(torch.from_numpy(norm_patches[train_indices]))
    val_dataset = torch.utils.data.TensorDataset(torch.from_numpy(norm_patches[val_indices]))

    if balance_tensors:
        train_tensor_ids = tensor_ids[train_indices]
        _, inverse, counts = np.unique(train_tensor_ids, return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse]
        generator = torch.Generator().manual_seed(seed)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.from_numpy(weights), num_samples=len(train_indices), replacement=True, generator=generator
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader


def per_tensor_val_loss(model, norm_patches, tensor_ids, val_indices, batch_size, device):
    """
    Mean squared reconstruction error of the validation patches, grouped by tensor index.

    Returns a dict {tensor_idx: (n_val_patches, mse)}.
    """
    model.eval()
    val_patches = norm_patches[val_indices]
    val_tensor_ids = tensor_ids[val_indices]

    sq_err = np.empty(val_patches.shape[0], dtype=np.float64)
    with torch.no_grad():
        for start in range(0, val_patches.shape[0], batch_size):
            stop = min(start + batch_size, val_patches.shape[0])
            batch = torch.from_numpy(val_patches[start:stop]).to(device)
            recon = model(batch)
            sq_err[start:stop] = ((recon - batch) ** 2).mean(dim=1).cpu().numpy()

    result = {}
    for t in np.unique(val_tensor_ids):
        mask = val_tensor_ids == t
        result[int(t)] = (int(mask.sum()), float(sq_err[mask].mean()))
    return result


def main():
    # parse args
    args = parse_args()

    # select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # set seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)

    # collect training patches from the selected tensors of all files
    patches, tensor_ids = collect_training_patches(
        args.infile, args.patch_x, args.patch_y, args.patch_z, args.tensor_sel
    )
    input_dim = args.patch_x * args.patch_y * args.patch_z
    assert patches.shape[1] == input_dim        # sanity
    assert patches.shape[0] == tensor_ids.shape[0]

    unique_ids, id_counts = np.unique(tensor_ids, return_counts=True)
    tensor_patch_counts = {int(t): int(c) for t, c in zip(unique_ids, id_counts)}
    print(f"\nTraining patches: {patches.shape[0]} from {len(args.infile)} file(s)")
    for t, c in tensor_patch_counts.items():
        print(f"  tensor {t}: {c} patches ({100.0 * c / patches.shape[0]:.2f}%)")

    # normalize patches
    norm_patches, norm_mean, norm_std = normalize_patches(patches)

    # build train/val split and dataloaders
    train_indices, val_indices = split_indices(norm_patches.shape[0], args.val_fraction, args.seed)
    train_loader, val_loader = build_dataloaders(
        norm_patches, tensor_ids, train_indices, val_indices,
        args.batch_size, args.num_workers, args.balance_tensors, args.seed,
    )

    # instantiate model and move to device
    model = PatchAutoencoder(input_dim=input_dim, latent_dim=args.latent_dim)
    model.to(device)

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    # loss criterion
    criterion = nn.MSELoss()

    # training loop
    print(f"\nTraining for {args.epochs} epochs (balance_tensors={args.balance_tensors})...")
    start_time_total = time.time()

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        start_time = time.time()

        avg_train_loss = run_train_epoch(model, train_loader, optimizer, criterion, device)
        avg_val_loss = run_val_epoch(model, val_loader, criterion, device)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

        elapsed = time.time() - start_time

        print(f"Epoch {epoch:3d}/{args.epochs}, "
              f"train_loss={avg_train_loss:.8f}, "
              f"val_loss={avg_val_loss:.8f}, "
              f"best_val_loss={best_val_loss:.8f}, "
              f"time={elapsed:.2f}s")

    total_time = time.time() - start_time_total
    print(f"\nTotal training time: {total_time:.2f}s")

    # per-tensor validation loss of the final model
    tensor_val_loss = per_tensor_val_loss(model, norm_patches, tensor_ids, val_indices, args.batch_size, device)
    print("\nPer-tensor validation loss (final model):")
    for t, (n, mse) in tensor_val_loss.items():
        print(f"  tensor {t}: {n} val patches, mse={mse:.8f}")

    # checkpoint the model
    # keys used by embed_vector_db.py match the mfa_faiss checkpoint format
    ckpt_dict = {
        "model_state_dict":     model.state_dict(),
        "input_dim":            input_dim,
        "latent_dim":           args.latent_dim,
        "patch_shape":          [args.patch_x, args.patch_y, args.patch_z],
        "normalization_mean":   norm_mean,
        "normalization_std":    norm_std,
        "train_loss_final":     avg_train_loss,
        "val_loss_final":       avg_val_loss,
        "best_val_loss":        best_val_loss,
        "infiles":              args.infile,
        "patch_x":              args.patch_x,
        "patch_y":              args.patch_y,
        "patch_z":              args.patch_z,
        "adaptive":             True,
        "tensor":               args.tensor,
        "balance_tensors":      args.balance_tensors,
        "tensor_patch_counts":  tensor_patch_counts,
        "tensor_val_loss":      tensor_val_loss,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    tensor_suffix = "" if args.tensor == "last" else f"_tensor{args.tensor}"
    ckpt_name = args.output_name or (
        f"mfa_adaptive_patch_autoencoder_{args.patch_x}x{args.patch_y}x{args.patch_z}_{args.latent_dim}"
        f"{tensor_suffix}.pt"
    )
    ckpt_path = os.path.join(args.output_dir, ckpt_name)
    torch.save(ckpt_dict, ckpt_path)
    print(f"\nSaved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
