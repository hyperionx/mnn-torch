"""Where everything on disk lives, resolved in one place.

The deposited archives in ``data/``, the figures in ``figures/``, the working output under
``outputs/``, and the event frame caches -- which are not shipped and are found either under
``data/caches/`` or wherever ``MNN_DATA_CACHE`` points.

One resolver, so the notebooks and the command line agree. Both reach the same files regardless of
the working directory they were started from, which they find by walking up to ``pyproject.toml``.

Filesystem paths for the recorded archives, generated figures and result grids.

This module is the one place that resolves ``data/``, so the notebooks and the command line agree
on where the archives, the fixtures and the caches live regardless of the working directory they
were started from.  Result grids a training run writes go under ``data/results``; nothing in
``data/`` itself is ever written by a run.

Because the package is installed editable, ``__file__`` resolves inside the real
repository ``src/`` tree, so the repository root -- and its sibling ``data/`` -- is
discoverable from the module location. Set ``MNN_DATA_DIR`` to override (e.g. for a
wheel install or CI where ``data/`` lives elsewhere).

The root is found by walking up to a SENTINEL (``pyproject.toml``), not by counting
parents. A fixed ``parents[2]`` keeps returning a directory
after a file changes depth in the tree; it just returns the wrong one, silently, and the
caller then reads or writes somewhere unintended. :func:`repo_root` raises instead.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

__all__ = [
    "repo_root",
    "data_dir",
    "results_dir",
    "device_data_mat",
    "save_result",
    "load_result",
    "ARCHIVES",
    "cache_dir",
    "reduced_dir",
    "PROFILES",
    "DEFAULT_PROFILE",
    "profile",
    "output_dir",
    "guard_not_shipped",
    "ShippedDataWriteError",
]

#: the file whose presence marks the repository / release root
SENTINEL = "pyproject.toml"

# ==========================================================================
# Execution profiles
#
# ``archived``     renders every figure from the shipped ``.npz`` archives and
#                  trains nothing. The default, because that is what a reader
#                  who just unpacked this package can actually run.
# ``reduced``      executes every producer on the compact fixtures, so the code
#                  paths are exercised without a publication-scale run.
# ``published``    runs the same pipeline on the full splits. Its outputs go
#                  under ``outputs/published/``, never into ``data/``.
#
# No profile may write into the shipped ``data/`` tree; :func:`guard_not_shipped`
# makes an attempt a raise rather than a surprise.
# ==========================================================================

#: The three execution profiles, in order of how much they run. These are the names
#: ``tools/reproduce.py`` takes on the command line, so there is one vocabulary.
PROFILES = ("archived", "reduced", "published")

#: Rendering from the archives is the default: it needs no data beyond this package
#: and cannot overwrite anything.
DEFAULT_PROFILE = "archived"


class ShippedDataWriteError(RuntimeError):
    """Raised when something tries to write inside the shipped ``data/`` tree."""


def profile() -> str:
    """The active profile from ``MNN_PROFILE``; ``archived`` when unset.

    Raises on an unrecognised value rather than falling back, because silently
    defaulting would make a mistyped ``publishd`` look like a successful
    no-training run.
    """
    p = os.environ.get("MNN_PROFILE", DEFAULT_PROFILE).strip().lower()
    if p not in PROFILES:
        raise ValueError(
            f"MNN_PROFILE={p!r} is not a profile; expected one of {PROFILES}")
    return p


def guard_not_shipped(path) -> Path:
    """Return ``path``, or raise if it lands inside the shipped ``data/`` tree.

    Call this on every write destination: ``data/`` holds the recorded results, and a run that
    overwrote one would destroy what the package exists to carry.
    """
    p = Path(path).expanduser().resolve()
    shipped = data_dir().resolve()
    if p == shipped or shipped in p.parents:
        raise ShippedDataWriteError(
            f"refusing to write to {p}: it is inside the shipped data directory "
            f"({shipped}). Generated output belongs under output_dir() -- see MNN_WORK_DIR.")
    return p


def output_dir(create: bool = True) -> Path:
    """Where the active profile may write. Never inside ``data/``.

    Every profile gets one, including ``archived``. What none of them gets is write access to
    the recorded archives.
    """
    d = work_dir() / profile()
    guard_not_shipped(d)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def repo_root() -> Path:
    """Root of the installed tree, found by sentinel; raises if there is none.

    Honours ``MNN_REPO_ROOT`` for wheel installs, where there is no source tree to
    walk up through.
    """
    env = os.environ.get("MNN_REPO_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for cand in here.parents:
        if (cand / SENTINEL).is_file():
            return cand
    raise RuntimeError(
        f"Could not locate the repository root: no {SENTINEL!r} above {here}. Set "
        "MNN_REPO_ROOT (or MNN_DATA_DIR) to say where data/ lives."
    )


def data_dir() -> Path:
    """Absolute path to the package ``data/`` directory (created if absent).

    Honours the ``MNN_DATA_DIR`` environment variable; otherwise resolves to
    ``<repo-root>/data`` from this module's location (editable install).
    """
    env = os.environ.get("MNN_DATA_DIR")
    if env:
        d = Path(env).expanduser().resolve()
    else:
        d = repo_root() / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir() -> Path:
    """``outputs/<profile>/results`` -- where a sweep's grids and tables go.

    Under ``outputs/``, not under ``data/``: everything a run generates belongs with the run, and
    ``data/`` holds only what was deposited.
    """
    p = guard_not_shipped(output_dir() / "results")
    p.mkdir(parents=True, exist_ok=True)
    return p


def device_data_mat() -> Path:
    """Path to the bundled SiOx multistate device fixture ``SiO_x-multistate-data.mat``.

    Resolves to ``data_dir()/SiO_x-multistate-data.mat`` when that exists. When
    ``MNN_DATA_DIR`` relocates the *writable* data dir (for MNIST downloads and
    result grids) the shipped fixture is not there, so we fall back to the
    repository-relative ``<repo-root>/data`` (discoverable from this module's
    location under the editable ``src/`` tree). The fixture is read-only, so it
    always ships with the repo even when results live elsewhere.
    """
    primary = data_dir() / "SiO_x-multistate-data.mat"
    if primary.exists():
        return primary
    repo_data = repo_root() / "data" / "SiO_x-multistate-data.mat"
    if repo_data.exists():
        return repo_data
    return primary


def archive_dir() -> Path:
    """``data/`` -- where the three shipped evidence archives live.

    The release ships exactly ``static``, ``retention`` and ``spiking`` as
    ``.npz`` + ``.json`` pairs. This is a read path: the ``publication`` profile
    writes elsewhere (see :func:`work_dir`) and consolidation into these files is
    a separate, validated step that never happens implicitly.
    """
    return data_dir()


#: The archives this package ships, by stem.
ARCHIVES = ("device", "static", "substitution", "all_volatile")


def archive(name: str) -> Path:
    """Path to one shipped archive by stem, e.g. ``archive("device")``."""
    if name not in ARCHIVES:
        raise ValueError(f"unknown archive {name!r}; this package ships {ARCHIVES}")
    return archive_dir() / f"{name}.npz"


def cache_dir() -> Path:
    """Where third-party datasets are downloaded to. Outside this package, always.

    No sample of MNIST, Fashion-MNIST, N-MNIST, SHD or DVS128 Gesture is distributed here: each
    carries its own upstream terms, which this package's licence does not and cannot grant. The
    preparation commands fetch them from their own sources into this directory, and nothing ever
    copies them back into the tree.

    ``MNN_DATA_CACHE`` overrides it; otherwise ``~/.cache/mnn-torch``.
    """
    env = os.environ.get("MNN_DATA_CACHE")
    d = Path(env).expanduser().resolve() if env else Path.home() / ".cache" / "mnn-torch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def reduced_dir() -> Path:
    """Where ``prepare_data.py reduced`` writes the small locally built subsets."""
    d = cache_dir() / "reduced"
    d.mkdir(parents=True, exist_ok=True)
    return d




def work_dir() -> Path:
    """Where the ``publication`` profile writes fresh records.

    Deliberately outside the repository by default, so a full campaign cannot
    overwrite a shipped archive by accident. Honours ``MNN_WORK_DIR``.
    """
    env = os.environ.get("MNN_WORK_DIR")
    d = Path(env).expanduser().resolve() if env else repo_root() / "outputs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_result(name: str, obj) -> Path:
    """Save ``obj`` as ``.npy`` under :func:`output_dir`, returning the path.

    Writes under :func:`output_dir`, never into ``data/``. That is where the shipped
    evidence lives, so a sweep writing there could overwrite a deposited record -- and
    the sidecar digests would then certify the overwritten file as authentic. The
    destination is guarded, not merely relocated.
    """
    path = guard_not_shipped(output_dir() / name)
    np.save(path, obj, allow_pickle=True)
    return path


def load_result(name: str):
    """Load a grid written by :func:`save_result`, or a shipped one.

    Looks in :func:`output_dir` first (a fresh run supersedes for the caller who
    just produced it), then in the shipped ``data/results``, which still carries
    read-only records such as the homeostasis sample archive.
    """
    for cand in (output_dir(create=False) / name, output_dir(create=False) / "results" / name):
        if cand.exists():
            return np.load(cand, allow_pickle=True).item()
    tried = [output_dir(create=False) / name, output_dir(create=False) / "results" / name]
    raise FileNotFoundError(
        f"{name} not found. Looked, in order, at:\n  "
        + "\n  ".join(str(t) for t in tried))
