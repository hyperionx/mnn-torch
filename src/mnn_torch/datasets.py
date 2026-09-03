"""Every input this package trains on, and the one registry that describes them.

Two kinds. The image datasets, MNIST and Fashion-MNIST, loaded through torchvision. And the
pre-binned event frame caches -- N-MNIST, SHD, DVS128 Gesture -- which are not shipped: they are
binned derivatives of public datasets, and :data:`DATASETS` states the geometry a supplied cache
must have. ``torch``/``torchvision`` are imported lazily inside the functions, so importing this
module costs nothing.

Dataset loading and preparation helpers for the mnn-torch experiments.

Two dataset paths feed the memristive spiking-network studies:

* **MNIST** -- the fault-recovery / homeostasis sweeps.
  :func:`ensure_mnist` downloads it once (into :func:`mnn_torch.archives.data_dir`
  by default) so that pooled worker processes can open it with ``download=False``;
  :func:`mnist_loaders` builds seeded train/test ``DataLoader`` pairs, optionally
  subsetting for a fast smoke run.

* **Fashion-MNIST** -- the second dataset for the paired homeostasis comparison.
  Same loaders, selected with ``dataset="fashion-mnist"``.

* **The pre-binned temporal caches** -- N-MNIST, SHD and DVS128 Gesture, plus
  sequential MNIST. :func:`load_arrays`, :func:`encode`, :func:`load_encoded` and
  :func:`batches` are verified bit-exact against the loader that produced the
  deposited caches.

``torch``/``torchvision`` are imported *lazily* inside the
functions so that importing :mod:`mnn_torch.data` (and hence :mod:`mnn_torch`)
never drags in those heavy trees; only the caller who actually needs a loader
pays for the import.
"""
from __future__ import annotations

import os

import numpy as np

from . import archives as paths

__all__ = [
    "ensure_images", "ensure_mnist", "image_loaders", "mnist_loaders",
    "SPEC", "DATASETS", "load_arrays", "encode", "load_encoded", "batches",
    "class_balanced_indices", "resolve_subset", "blank_like",
    "pack_frames", "unpack_frames",
]


#: torchvision class name per supported image dataset.
_IMAGE_DATASETS = {"mnist": "MNIST", "fashion-mnist": "FashionMNIST"}


def _tv_dataset(dataset: str):
    """The torchvision class for ``dataset``, with a specific error if unknown."""
    import torchvision
    try:
        return getattr(torchvision.datasets, _IMAGE_DATASETS[dataset])
    except KeyError:
        raise ValueError(f"unknown image dataset {dataset!r}; supported: "
                         f"{sorted(_IMAGE_DATASETS)}") from None



# --------------------------------------------------------------------------
# MNIST (fault-recovery / homeostasis sweeps)
# --------------------------------------------------------------------------
def ensure_images(dataset="mnist", data_dir=None):
    """Download ``dataset`` once (train + test) so workers can use ``download=False``.

    ``data_dir`` defaults to :func:`mnn_torch.archives.data_dir`. Returns the
    resolved data directory as a string so callers can thread it to workers.
    """
    import torchvision.transforms as T

    cls = _tv_dataset(dataset)
    data_dir = str(paths.cache_dir()) if data_dir is None else str(data_dir)
    tfm = T.Compose([T.ToTensor()])
    cls(data_dir, train=True, download=True, transform=tfm)
    cls(data_dir, train=False, download=True, transform=tfm)
    return data_dir


def ensure_mnist(data_dir=None):
    """Back-compatible alias for ``ensure_images("mnist", data_dir)``."""
    return ensure_images("mnist", data_dir)


def image_loaders(
    data_dir=None,
    seed=0,
    batch_size=64,
    train_subset=None,
    test_subset=None,
    *,
    num_workers=0,
    pin_memory=None,
    persistent_workers=False,
    dataset="mnist",
):
    """Build seeded MNIST train/test ``DataLoader`` pairs.

    Lifted from ``gate_homeostasis_recovery._data_loaders``: the train loader is
    shuffled under a per-run ``torch.Generator`` seed and drops the last partial
    batch; the test loader is deterministic. ``train_subset`` / ``test_subset``
    (if given) take the leading ``n`` examples for a fast smoke run. ``pin_memory``
    defaults to cuda availability and the worker controls are optional, preserving
    single-process behaviour. Assumes MNIST is already present (see
    :func:`ensure_mnist`); opens with ``download=False``.
    """
    import torch
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset

    cls = _tv_dataset(dataset)
    data_dir = str(paths.cache_dir()) if data_dir is None else str(data_dir)
    tfm = T.Compose([T.ToTensor(), T.Normalize((0,), (1,))])
    train = cls(data_dir, train=True, download=False, transform=tfm)
    test = cls(data_dir, train=False, download=False, transform=tfm)
    if train_subset:
        train = Subset(train, range(train_subset))
    if test_subset:
        test = Subset(test, range(test_subset))
    if pin_memory is None:
        pin_memory = bool(torch.cuda.is_available())
    num_workers = int(num_workers)
    persistent_workers = bool(persistent_workers and num_workers > 0)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              drop_last=True, generator=g, num_workers=num_workers,
                              pin_memory=pin_memory,
                              persistent_workers=persistent_workers)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False,
                             drop_last=True, num_workers=num_workers,
                             pin_memory=pin_memory,
                             persistent_workers=persistent_workers)
    return train_loader, test_loader


def mnist_loaders(*args, **kw):
    """Back-compatible alias for :func:`image_loaders` on MNIST."""
    kw.setdefault("dataset", "mnist")
    return image_loaders(*args, **kw)


# --------------------------------------------------------------------------
# The pre-binned temporal caches (N-MNIST, SHD, DVS128 Gesture, seq-MNIST)
# --------------------------------------------------------------------------
# Verified bit-exact against the loader that produced the deposited caches.
#
# Encoding (event caches only):  x -> 10 * log1p(x) / log(256)
#     a binary cache {0, 1}  ->  {0, 1.25}  exactly, because log(2)/log(256) = 1/8.
# Do not "simplify" this to {0, 1}: the Poole-Frenkel forward map is nonlinear,
# so a 1.25x change in drive is a different network, not a rescaled one.

# The single dataset registry. It agrees with the specification the deposited
# caches were built under on source/T/shape/classes/kind for all three event
# datasets, and additionally carries seq-MNIST plus the architecture and subset
# fields the temporal models need. ``SPEC`` below is a derived view, not a second
# source of truth, so the two cannot drift apart.
DATASETS = {'seqmnist': {'kind': 'dense',
              'source': 'torchvision.datasets.MNIST(download=False)',
              'T': 28,
              'num_inputs': 28,
              'num_hidden': 64,
              'num_outputs': 10,
              'n_train_full': 60000,
              'n_test_full': 10000,
              'train_subset': 12000,
              'test_subset': None,
              'encode': 'x/255',
              'chance': 10.0},
 'nmnist': {'kind': 'conv',
            'source': 'nmnist_frames.npz',
            'T': 8,
            'input_shape': (2, 17, 17),
            'num_outputs': 10,
            'num_kernels': 3,
            'num_conv1': 4,
            'num_conv2': 8,
            'max_pooling': 2,
            'n_train_full': 10000,
            'n_test_full': 5000,
            'train_subset': None,
            'test_subset': None,
            'encode': '10*log1p(x)/log(256)',
            'chance': 10.0},
 'shd': {'kind': 'dense',
         'source': 'shd_frames.npz',
         'T': 50,
         'num_inputs': 700,
         'num_hidden': 64,
         'num_outputs': 20,
         'n_train_full': 6000,
         'n_test_full': 2000,
         'train_subset': None,
         'test_subset': None,
         'encode': '10*log1p(x)/log(256)',
         'chance': 5.0},
 'dvsgesture': {'kind': 'conv',
                'source': 'dvsgesture_frames.npz',
                'T': 12,
                'input_shape': (2, 32, 32),
                'num_outputs': 11,
                'num_kernels': 3,
                'num_conv1': 4,
                'num_conv2': 8,
                'max_pooling': 2,
                'n_train_full': 1176,
                'n_test_full': 288,
                'train_subset': None,
                'test_subset': None,
                'encode': '10*log1p(x)/log(256)',
                'chance': 9.090909090909092}}


def _spec_view():
    """``{name: (file, T, shape, classes, kind)}`` derived from :data:`DATASETS`.

    Event caches only -- seq-MNIST has no cache file. Kept because it is the
    shape the encoding helpers below were written against.
    """
    out = {}
    for name, d in DATASETS.items():
        src = d.get("source", "")
        if not src.endswith(".npz"):
            continue
        shape = tuple(d["input_shape"]) if d.get("input_shape") else (d["num_inputs"],)
        out[name] = (src, d["T"], shape, d["num_outputs"], d["kind"])
    return out


SPEC = _spec_view()


def load_arrays(dataset, data_root=None):
    """``(Xtr, ytr, Xte, yte)`` as numpy, unconverted (uint8 stays uint8: 8x memory).

    ``data_root`` defaults to :func:`mnn_torch.archives.cache_dir`, since the event
    caches are fetched rather than shipped.
    """
    import numpy as np

    root = paths.cache_dir() if data_root is None else data_root
    if dataset == "seqmnist":                       # Dense 28x28, encode x/255
        import torchvision
        tr = torchvision.datasets.MNIST(str(root), train=True, download=False)
        te = torchvision.datasets.MNIST(str(root), train=False, download=False)
        return (tr.data.numpy(), tr.targets.numpy(),
                te.data.numpy(), te.targets.numpy())
    from pathlib import Path
    name = SPEC[dataset][0]
    return _load_frames(name, root, data_root)


#: Suffixes the bit-packed frame caches use. See :func:`pack_frames`.
PACKED_SUFFIX = "_packed"
SHAPE_SUFFIX = "_shape"


def pack_frames(arrays: dict) -> dict:
    """Bit-pack the binary frame tensors of an event cache.

    The event frames are strictly ``{0, 1}`` yet stored as ``uint8``, i.e. eight
    bits per bit. ``np.packbits`` removes that, and it is worth doing even though
    the container is already deflate-compressed: measured over the three shipped
    caches the total falls from 27.76 MB to 20.77 MB, a 25% saving. The gain is
    well under the naive 8x because deflate was already exploiting the byte-level
    redundancy that packing removes.

    Lossless and exactly invertible by :func:`unpack_frames`. Non-binary and 1-D
    arrays (labels, shape scalars) pass through untouched.
    """
    out = {}
    for k, a in arrays.items():
        a = np.asarray(a)
        if a.dtype == np.uint8 and a.ndim > 1:
            uniq = np.unique(a)
            if not set(uniq.tolist()) <= {0, 1}:
                raise ValueError(
                    f"{k!r} is uint8 but not binary (values {uniq[:5]}...); "
                    "bit-packing would be lossy")
            out[f"{k}{PACKED_SUFFIX}"] = np.packbits(a.reshape(-1))
            out[f"{k}{SHAPE_SUFFIX}"] = np.asarray(a.shape, dtype=np.int64)
        else:
            out[k] = a
    return out


def unpack_frames(z, key):
    """Read ``key`` from a frame cache, unpacking it if it was bit-packed.

    Accepts both layouts, so a cache written before packing still loads.
    """
    if key in getattr(z, "files", ()):
        return z[key]
    pk, sh = f"{key}{PACKED_SUFFIX}", f"{key}{SHAPE_SUFFIX}"
    if pk not in z.files:
        raise KeyError(f"{key!r} absent, packed or otherwise; have {list(z.files)}")
    shape = tuple(int(v) for v in z[sh])
    n = int(np.prod(shape))
    return np.unpackbits(z[pk])[:n].reshape(shape).astype(np.uint8)


def _load_frames(name, root, data_root):
    """Locate and read one event frame cache, packed or plain."""
    from pathlib import Path
    # The three event frame caches are shipped, under data/caches/, so look there
    # as well as in the download cache. Resolving only to cache_dir() sent every
    # event-dataset call to an empty directory and then reported "the event caches
    # are not shipped", which was false and made netbench.main() unrunnable on a
    # complete checkout.
    # The caller's root is tried first, so an explicit override still wins, but the
    # shipped location is always a fallback. Gating the fallback on
    # ``data_root is None`` was too narrow: run_capability passes
    # ``data_root=str(paths.cache_dir())`` explicitly, so every event-dataset
    # capability cell failed with "not found" while the file sat in data/caches/.
    candidates = [Path(root) / name]
    shipped = paths.data_dir() / "caches" / name
    if shipped not in candidates:
        candidates.append(shipped)
    for p in candidates:
        if p.exists():
            with np.load(p) as z:
                return (unpack_frames(z, "Xtr"), z["ytr"],
                        unpack_frames(z, "Xte"), z["yte"])
    raise FileNotFoundError(
        f"{name} not found. Looked, in order, at:\n  "
        + "\n  ".join(str(c) for c in candidates)
        + "\nSet MNN_DATA_CACHE to point at a directory holding it.")


def encode(dataset, xb, device="cpu"):
    """Batch -> ``(T, B, ...)`` float32 tensor with the dataset's exact encoding.

    Seq-MNIST streams one 28-pixel row per timestep. The event caches use
    ``10*log1p(x)/log(256)``; all three are measured binary and
    ``log(2)/log(256) = 1/8``, so that map sends ``{0, 1}`` to ``{0, 1.25}``
    exactly.

    Do not "simplify" it to ``{0, 1}`` to make the layers' binary fast paths
    fire. The Poole-Frenkel map is nonlinear, so cutting the drive by 1.25x cuts
    the per-synapse current by 1.46-3.74x (measured over the fitted conductance
    grid, mean 1.79), takes the layer-1 output magnitude down 2.37x, and takes
    the fraction of hidden units driven over threshold from 13.6% to 3.2% -- a
    different network, not a rescaled one. The guard was relaxed instead
    (``layers.py``: ``single_nonzero_value``), so the drive stays exactly as
    encoded.

    Verified bit-exact on all three caches against the loader that produced
    them.
    """
    import math

    import numpy as np
    import torch

    x = torch.as_tensor(np.ascontiguousarray(xb), dtype=torch.float32)
    if dataset == "seqmnist":
        return x.div(255.0).permute(1, 0, 2).to(device)          # (28, B, 28)
    x = 10.0 * torch.log1p(x) / math.log(256.0)                  # {0,1} -> {0,1.25}
    if SPEC[dataset][4] == "dense":
        return x.permute(1, 0, 2).to(device)                     # (T, B, 700)
    return x.permute(1, 0, 2, 3, 4).to(device)                   # (T, B, C, H, W)


def load_encoded(dataset, data_root=None, n_train=None, n_test=None, device="cpu"):
    """Fully encoded ``(x_train, y_train, x_test, y_test)``; x is ``(T, N, ...)`` float32.

    Memory warning: SHD float32 full train is 6000*50*700*4 = 840 MB. Pass
    ``n_train``/``n_test``, or keep the uint8 arrays and call :func:`encode` per batch.
    """
    import torch

    Xtr, ytr, Xte, yte = load_arrays(dataset, data_root)
    if n_train is not None:
        Xtr, ytr = Xtr[:n_train], ytr[:n_train]
    if n_test is not None:
        Xte, yte = Xte[:n_test], yte[:n_test]
    return (encode(dataset, Xtr, device), torch.as_tensor(ytr, dtype=torch.long),
            encode(dataset, Xte, device), torch.as_tensor(yte, dtype=torch.long))


def batches(dataset, X, y, batch_size, shuffle=False, seed=0, device="cpu"):
    """Lazy encoder: yields ``(xs (T,B,...) float32, yb (B,) long)`` from uint8 arrays."""
    import numpy as np
    import torch

    idx = np.arange(len(X))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), batch_size):
        j = idx[i:i + batch_size]
        yield encode(dataset, X[j], device), torch.as_tensor(y[j], dtype=torch.long)


# --------------------------------------------------------------------------
# Deterministic class-balanced subsets
# --------------------------------------------------------------------------
#: Seed salt shared by every deterministic selection, so a subset drawn in a
#: spawned worker matches the parent's. Absorbed with the selection code that
#: uses it -- it is not a free parameter.
SUBSET_SALT = 20260803

#: Split identifier folded into the seed, so the train and test selections of one
#: dataset cannot collide.
SPLIT_ID = {"train": 0, "test": 1}


def class_balanced_indices(y, subset_seed: int, split: str, per_class):
    """Deterministic, spawn-stable, class-balanced index selection.

    ``np.random.default_rng`` is seeded from a list of plain ints, so nothing is
    inherited from the parent interpreter's global RNG state and a spawn child
    reproduces the parent's selection exactly (verified). ``per_class=None``
    returns every index (used for the test splits, so reproduced accuracies land
    on the archive's integer ``100/N`` lattice).

    The selection is nested in ``per_class``: the k=20 prefix of a class is the
    first 20 of its k=50 permutation, so shrinking a subset never reshuffles it.
    """
    import numpy as np

    y = np.asarray(y)
    out = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if per_class is None:
            out.append(idx)
            continue
        rng = np.random.default_rng(
            [SUBSET_SALT, int(subset_seed), SPLIT_ID[split], int(c)])
        out.append(np.sort(rng.permutation(idx)[:int(per_class)]))
    return np.concatenate(out)


def resolve_subset(y, n_target, subset_seed, split):
    """Turn a target total sample count into class-balanced indices."""
    import numpy as np

    if not n_target:
        return class_balanced_indices(y, subset_seed, split, None)
    n_classes = int(np.unique(y).size)
    per_class = max(1, int(n_target) // n_classes)
    return class_balanced_indices(y, subset_seed, split, per_class)


def blank_like(xs):
    """A stimulus-free continuation of the same shape as one streamed batch."""
    import torch

    return torch.zeros_like(xs[:1])
