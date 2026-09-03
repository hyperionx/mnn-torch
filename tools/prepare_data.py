#!/usr/bin/env python3
"""Download the third-party datasets and build the inputs a training profile needs.

    python tools/prepare_data.py reduced      the small subsets `reduced` runs on
    python tools/prepare_data.py published    the full frame caches `published` needs
    python tools/prepare_data.py reduced --list        what it would build, and where

Needs the ``datasets`` extra: ``uv sync --extra datasets``.

NO THIRD-PARTY DATASET SAMPLE IS DISTRIBUTED WITH THIS PACKAGE. MNIST, Fashion-MNIST, N-MNIST, SHD
and DVS128 Gesture each carry their own upstream terms, which this package's licence does not grant.
This command fetches them from their own sources into ``~/.cache/mnn-torch`` -- outside the tree,
never copied back into it -- and builds the subsets there. See ``THIRD_PARTY_DATA.md``.

Downloading is explicit on purpose: ``tools/reproduce.py`` never reaches the network, so a run
either finds prepared inputs or says which command builds them.

WHAT EACH PROFILE GETS.

``reduced`` needs small, quick inputs, built by one deterministic rule rather than a stored list of
indices:

  * MNIST and Fashion-MNIST: the first 100 training and first 50 test examples OF EACH CLASS.
  * the event datasets: the first 20 test examples OF EACH CLASS, of which the first 12 become
    reduced training data and the remaining 8 reduced test data.

``published`` needs the full frame caches at the counts ``data/datasets.json`` declares, and the
image datasets in the download cache for torchvision to open. The manifest does not record which
examples its subsets took, so this takes the first N of each official split.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from mnn_torch import archives as paths                                  # noqa: E402
from mnn_torch.datasets import SPEC, pack_frames                         # noqa: E402

#: dataset -> (tonic class, spatial downsample factor or None, whether frames carry channels)
EVENT = {
    "nmnist": ("NMNIST", 0.5, True),
    "shd": ("SHD", None, False),
    "dvsgesture": ("DVSGesture", 0.25, True),
}

#: Every event dataset the pipeline has a stage for, and therefore what a bare invocation builds.
#: N-MNIST and DVS128 Gesture are read convolutionally; SHD is a 700-channel stream with no spatial
#: structure and is read densely.
NEEDED_EVENT = ("nmnist", "shd", "dvsgesture")

#: dataset -> torchvision class name
IMAGE = {"mnist": "MNIST", "fashion-mnist": "FashionMNIST"}

#: The reduced rule, in one place. Changing a number here changes what `reduced` runs on.
PER_CLASS_IMAGE_TRAIN, PER_CLASS_IMAGE_TEST = 100, 50
PER_CLASS_EVENT, PER_CLASS_EVENT_TRAIN = 20, 12


def manifest():
    return json.loads((ROOT / "data" / "datasets.json").read_text())["datasets"]


def _need_tonic():
    try:
        import tonic                                                     # noqa: F401
    except ImportError:
        raise SystemExit("tonic is not installed: `uv sync --extra datasets`, or "
                         "`pip install tonic==1.6.0`.")


def _first_per_class(labels, n_per_class):
    """Indices of the first ``n_per_class`` examples of each class, in dataset order.

    Deterministic and needs no stored index list: the rule reproduces the selection from the
    dataset itself, so nothing about which examples were chosen has to be distributed.
    """
    labels = np.asarray(labels)
    taken, out = {}, []
    for i, y in enumerate(labels):
        y = int(y)
        if taken.get(y, 0) < n_per_class:
            taken[y] = taken.get(y, 0) + 1
            out.append(i)
    return np.asarray(out, dtype=np.int64)


# ---------------------------------------------------------------------------
# image datasets
# ---------------------------------------------------------------------------
def _image_split(dataset, train, root):
    import torchvision

    cls = getattr(torchvision.datasets, IMAGE[dataset])
    ds = cls(root=str(root), train=train, download=True)
    x = ds.data.numpy() if hasattr(ds.data, "numpy") else np.asarray(ds.data)
    y = ds.targets.numpy() if hasattr(ds.targets, "numpy") else np.asarray(ds.targets)
    return x.astype(np.uint8), y.astype(np.int64)


def build_reduced_images(dataset, out_dir, raw_dir):
    xtr, ytr = _image_split(dataset, True, raw_dir)
    xte, yte = _image_split(dataset, False, raw_dir)
    itr = _first_per_class(ytr, PER_CLASS_IMAGE_TRAIN)
    ite = _first_per_class(yte, PER_CLASS_IMAGE_TEST)
    # (n, 1, 28, 28), the shape the dense network's loader takes
    pick = lambda x, i: x[i].reshape(len(i), 1, 28, 28)                  # noqa: E731
    dest = out_dir / f"{dataset}_images.npz"
    np.savez_compressed(dest, Xtr=pick(xtr, itr), ytr=ytr[itr],
                        Xte=pick(xte, ite), yte=yte[ite])
    print(f"  {dataset:14} {len(itr)} train, {len(ite)} test  -> {dest.name} "
          f"({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# ---------------------------------------------------------------------------
# event datasets
# ---------------------------------------------------------------------------
def _download_help(dataset, cls, raw_dir, exc):
    """What to do when an upstream download fails, which is not this package's to fix.

    Concrete on purpose: an instruction to "obtain it from the source" is no use unless it names
    the file, where it goes, and how to tell you got the right one.
    """
    import tonic

    where = raw_dir / cls.__name__
    lines = [f"{dataset}: the downloader could not fetch it ({exc}).",
             f"    This is upstream, not a fault here: the URL tonic {tonic.__version__} carries "
             f"may have moved, or the dataset may require accepting its terms at its source.",
             f"    Fetch it yourself -- see THIRD_PARTY_DATA.md for the source and its terms -- "
             f"and put it where tonic looks:"]
    for split in ("test", "train"):
        fn = getattr(cls, f"{split}_filename", None)
        md5 = getattr(cls, f"{split}_md5", None)
        url = getattr(cls, f"{split}_url", None)
        if fn:
            lines.append(f"        {where / fn}")
            if md5:
                lines.append(f"            md5 {md5}")
            if url:
                lines.append(f"            tonic fetches this from {url}")
    folders = [getattr(cls, f"{sp}_filename", "").removesuffix(".tar.gz").removesuffix(".zip")
               for sp in ("test", "train")]
    folders = [f for f in folders if f]
    if folders:
        lines.append(f"    Already-extracted data works too: tonic walks {where}/"
                     f"{{{','.join(folders)}}} for *.npy.")
    lines.append("    Then run this command again.")
    return "\n".join(lines)


def _binning(dataset):
    """The transform that takes raw events to the declared frame geometry."""
    import tonic
    import tonic.transforms as TT

    cls_name, spatial, _has_channel = EVENT[dataset]
    cls = getattr(tonic.datasets, cls_name)
    t_bins = int(manifest()[dataset]["binning"]["t_bins"])
    sensor = cls.sensor_size
    steps = []
    if spatial is not None:
        steps.append(TT.Downsample(spatial_factor=spatial))
        sensor = (int(sensor[0] * spatial), int(sensor[1] * spatial), sensor[2])
    steps.append(TT.ToFrame(sensor_size=sensor, n_time_bins=t_bins))
    return cls, t_bins, (TT.Compose(steps) if len(steps) > 1 else steps[0])


def _to_frame(dataset, frame, t_bins):
    """One transformed sample as a binary ``uint8`` frame at the registry geometry."""
    _cls_name, _spatial, has_channel = EVENT[dataset]
    shape = tuple(SPEC[dataset][2])
    f = np.asarray(frame)
    if not has_channel:
        f = f.reshape(t_bins, -1)              # a 1-D sensor returns singleton spatial axes
    # binary, not counts: the representation is presence per bin per channel, and packbits is
    # lossless only on binary frames
    return (f > 0).astype(np.uint8).reshape(t_bins, *shape)


def _event_frames(dataset, train, raw_dir, want=None):
    """One split, binned to the declared geometry and binarised. Returns ``(X, y)``."""
    cls, t_bins, tf = _binning(dataset)

    try:
        ds = cls(save_to=str(raw_dir), train=train, transform=tf)
    except (RuntimeError, OSError) as exc:
        raise SystemExit(_download_help(dataset, cls, raw_dir, exc)) from None
    n = len(ds) if want is None else min(want, len(ds))
    if want is not None and len(ds) < want:
        raise SystemExit(f"{dataset}: the official {'train' if train else 'test'} split has "
                         f"{len(ds)} examples, fewer than the {want} the manifest declares")
    shape = tuple(SPEC[dataset][2])
    X = np.empty((n, t_bins, *shape), dtype=np.uint8)
    y = np.empty(n, dtype=np.int64)
    for i in range(n):
        frame, label = ds[i]
        X[i] = _to_frame(dataset, frame, t_bins)
        y[i] = int(label)
        if (i + 1) % 500 == 0:
            print(f"    {dataset} {'train' if train else 'test'}: {i + 1}/{n}", flush=True)
    return X, y


def build_reduced_events(dataset, out_dir, raw_dir):
    """The first 20 test examples per class, split 12 train / 8 test.

    Two passes, because binning is the expensive step and selection does not need it. The first
    reads labels from the untransformed dataset -- about 2 ms a sample -- and STOPS as soon as
    every class has its 20. The second bins only those. Binning the whole split first and then
    discarding 80% of it costs several times as much.
    """
    cls, t_bins, tf = _binning(dataset)
    n_classes = int(SPEC[dataset][3])
    try:
        plain = cls(save_to=str(raw_dir), train=False)          # labels only, no binning
    except (RuntimeError, OSError) as exc:
        raise SystemExit(_download_help(dataset, cls, raw_dir, exc)) from None

    taken, keep = {}, []
    for i in range(len(plain)):
        label = int(plain[i][1])
        if taken.get(label, 0) < PER_CLASS_EVENT:
            taken[label] = taken.get(label, 0) + 1
            keep.append((i, label))
        if len(taken) == n_classes and min(taken.values()) >= PER_CLASS_EVENT:
            break
    short = {k: v for k, v in sorted(taken.items()) if v < PER_CLASS_EVENT}
    if short or len(taken) < n_classes:
        raise SystemExit(f"{dataset}: the test split does not hold {PER_CLASS_EVENT} examples of "
                         f"every class; saw {len(taken)} of {n_classes} classes, short: {short}")
    print(f"    {dataset}: {len(keep)} of {len(plain)} test examples selected, binning those",
          flush=True)

    binned = cls(save_to=str(raw_dir), train=False, transform=tf)
    shape = tuple(SPEC[dataset][2])
    X = np.empty((len(keep), t_bins, *shape), dtype=np.uint8)
    y = np.empty(len(keep), dtype=np.int64)
    seen, is_train = {}, np.zeros(len(keep), dtype=bool)
    for k, (i, label) in enumerate(keep):
        X[k] = _to_frame(dataset, binned[i][0], t_bins)
        y[k] = label
        # within each class, the first PER_CLASS_EVENT_TRAIN go to training
        seen[label] = seen.get(label, 0) + 1
        is_train[k] = seen[label] <= PER_CLASS_EVENT_TRAIN
    dest = out_dir / manifest()[dataset]["cache_file"]
    np.savez_compressed(dest, **pack_frames({"Xtr": X[is_train], "ytr": y[is_train],
                                             "Xte": X[~is_train], "yte": y[~is_train]}))
    print(f"  {dataset:14} {int(is_train.sum())} train, {int((~is_train).sum())} test  "
          f"-> {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def build_published_events(dataset, out_dir, raw_dir):
    entry = manifest()[dataset]
    xtr, ytr = _event_frames(dataset, True, raw_dir, want=int(entry["split"]["train"]))
    xte, yte = _event_frames(dataset, False, raw_dir, want=int(entry["split"]["test"]))
    dest = out_dir / entry["cache_file"]
    np.savez_compressed(dest, **pack_frames({"Xtr": xtr, "ytr": ytr, "Xte": xte, "yte": yte}))
    print(f"  {dataset:14} {len(ytr)} train, {len(yte)} test  -> {dest.name} "
          f"({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# ---------------------------------------------------------------------------
def plan(profile):
    """What would be built, as ``(destination directory, description lines)``."""
    m = manifest()
    if profile == "reduced":
        out = paths.reduced_dir()
        rows = [f"{d:14} {PER_CLASS_IMAGE_TRAIN}/class train, {PER_CLASS_IMAGE_TEST}/class test "
                f"-> {d}_images.npz" for d in sorted(IMAGE)]
        rows += [f"{d:14} first {PER_CLASS_EVENT}/class of the test split, "
                 f"{PER_CLASS_EVENT_TRAIN} train / {PER_CLASS_EVENT - PER_CLASS_EVENT_TRAIN} test "
                 f"-> {m[d]['cache_file']}" for d in NEEDED_EVENT]
    else:
        out = paths.cache_dir()
        rows = [f"{d:14} downloaded into {paths.cache_dir()}, where the loaders look"
                for d in sorted(IMAGE)]
        rows += [f"{d:14} {m[d]['split']['train']} train, {m[d]['split']['test']} test "
                 f"-> {m[d]['cache_file']}  frames {m[d]['frame_shape']}" for d in NEEDED_EVENT]
    return out, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profile", choices=("reduced", "published"))
    ap.add_argument("--dataset", default=None,
                    help="one dataset only (default: every one the profile needs)")
    ap.add_argument("--raw", default=None,
                    help="where the downloads go (default: <cache>/raw)")
    ap.add_argument("--list", action="store_true", help="print what would be built, and stop")
    a = ap.parse_args(argv)

    out_dir, rows = plan(a.profile)
    raw_dir = pathlib.Path(a.raw).expanduser().resolve() if a.raw else paths.cache_dir() / "raw"
    print(f"  {a.profile}: building into {out_dir}")
    print(f"  downloads go to           {raw_dir}")
    for r in rows:
        print(f"    {r}")
    if a.list:
        print("  nothing downloaded. Drop --list to build.")
        return 0

    print("  these datasets are third-party and carry their own terms; see THIRD_PARTY_DATA.md")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    images = [a.dataset] if a.dataset in IMAGE else ([] if a.dataset else sorted(IMAGE))
    events = [a.dataset] if a.dataset in EVENT else ([] if a.dataset else list(NEEDED_EVENT))
    if a.dataset and not (images or events):
        raise SystemExit(f"unknown dataset {a.dataset!r}; have {sorted(IMAGE) + sorted(EVENT)}")

    if a.profile == "reduced":
        for d in images:
            build_reduced_images(d, out_dir, raw_dir)
        if events:
            _need_tonic()
        for d in events:
            build_reduced_events(d, out_dir, raw_dir)
        print("  now: python tools/reproduce.py reduced")
    else:
        # THE IMAGE DATASETS GO WHERE THE LOADERS LOOK, which is cache_dir() -- not the raw
        # directory tonic uses for its own archives. `image_loaders` and `run_dense_homeostasis`
        # both resolve to `paths.cache_dir()`, so downloading a level deeper would leave the
        # static and homeostasis stages unable to find what this command had just fetched.
        image_root = paths.cache_dir()
        for d in images:
            _image_split(d, True, image_root)  # download only; torchvision opens them itself
            _image_split(d, False, image_root)
            print(f"  {d:14} downloaded into {image_root}")
        if events:
            _need_tonic()
        for d in events:
            build_published_events(d, out_dir, raw_dir)
        print("  now: python tools/reproduce.py published geometry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
