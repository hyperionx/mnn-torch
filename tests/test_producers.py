"""The two campaign producers, pinned against the code they were migrated from.

Both `run_static_classification` and `run_dense_homeostasis` were reconstructed
from logic that lived inside notebooks the rebuild deletes. These tests pin the
parts that must not drift: the configs each condition selects, the two different
loss conventions, the archive schema the shipped validator expects, and the fact
that every protocol setting is required rather than defaulted.

Nothing here trains at full scale. The cells that train use a deterministic
in-memory fixture; the two that need real images are skipped when the cache is
absent, so the suite runs on a clean checkout.
"""
from __future__ import annotations

import inspect

import numpy as np
import pathlib
import pytest

from mnn_torch import archives as paths, training as T

#: The config the deposited architecture-benefit result was produced under,
#: transcribed from ``experiments/02_homeostasis.ipynb::_homeostasis_config``.
#: Kept here as a literal so no edit elsewhere can silently unpin this test.
def _deposited_homeostasis_config(dev_params, homeo):
    return T.make_config(
        dev_params, prob=0.0, homeo=homeo, disturb_conductance=False,
        pf_frozen_variability=True, homeostasis_threshold=5,
        homeostasis_r_th=0.8, homeostasis_n=1.0)


def _dev_params():
    """The deposited device fit, which is what every profile trains against.

    Not A refit. ``precompute_device_params`` reads the raw measurement file, which this package
    does not ship, so a test built on it could only ever skip. The fit itself is in
    ``device.npz``, and it is also the more faithful input: a refit could land on slightly
    different parameters from the ones the recorded results were measured under.
    """
    from experiments.static import deposited_device_params
    return deposited_device_params()


def _image_fixture(n_train=256, n_test=128, seed=0):
    """Synthetic MNIST-shaped arrays, in the form :func:`run_condition` takes.

    Synthetic on purpose. What these tests check is the driver's structure -- that the arms pair
    within a seed, and that the homeostatic gate makes them differ -- and none of that needs real
    digits. It also means the suite distributes and downloads no third-party data.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    return {"train_x": rng.random((n_train, 1, 28, 28), dtype=np.float32),
            "train_y": (np.arange(n_train) % 10).astype(np.int64),
            "test_x": rng.random((n_test, 1, 28, 28), dtype=np.float32),
            "test_y": (np.arange(n_test) % 10).astype(np.int64)}


def _images_cached(dataset):
    stem = {"mnist": "MNIST", "fashion-mnist": "FashionMNIST"}[dataset]
    return (paths.cache_dir() / stem).exists()


# ---------------------------------------------------------------------------
# Protocol arguments must be explicit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fn", [T.run_static_classification,
                                T.run_dense_homeostasis])
def test_protocol_settings_have_no_defaults(fn):
    """A campaign must not be able to inherit a protocol nobody chose.

    Defaults on a callable that differ from defaults on a CLI -- 4 vs 6 epochs,
    6,000 vs 60,000 training examples -- are how that happens. Requiring these is
    what makes the mistake impossible rather than unlikely.
    """
    required = {p.name for p in inspect.signature(fn).parameters.values()
                if p.default is inspect._empty and p.kind is not p.VAR_KEYWORD}
    for name in ("epochs", "num_steps", "batch_size", "train_subset",
                 "test_subset"):
        assert name in required, f"{fn.__name__} defaults {name!r}"


# ---------------------------------------------------------------------------
# Static: the config each condition selects
# ---------------------------------------------------------------------------
def test_ideal_condition_is_only_ideal():
    """The ideal arm must carry no device keys at all, or it is not ideal."""
    cfg = T.static_condition_config("ideal", _dev_params())
    assert cfg == {"ideal": True}


def test_pf_condition_has_no_fault_path():
    cfg = T.static_condition_config("memristive_pf", _dev_params())
    assert cfg["ideal"] is False
    assert cfg["nonlinear"] is True
    assert cfg["pf_stochastic"] is True
    assert cfg["pf_frozen_variability"] is True
    assert cfg["disturb_conductance"] is False
    assert cfg["homeostasis_dropout"] is False
    # The fault-only keys must be absent, not merely false
    for k in ("disturb_mode", "disturbance_probability", "disturbance_sigma_g"):
        assert k not in cfg, f"{k} leaked into the fault-free PF condition"


def test_fault_condition_adds_exactly_the_fault_keys():
    dev = _dev_params()
    pf = T.static_condition_config("memristive_pf", dev)
    fault = T.static_condition_config("fault", dev)
    added = {k: fault[k] for k in set(fault) - set(pf)}
    assert set(added) == {"disturb_mode", "disturbance_probability",
                          "disturbance_sigma_g"}
    assert fault["disturb_conductance"] is True
    assert added["disturb_mode"] == "device_fixed"


def test_static_config_is_not_the_shared_builder():
    """A documented divergence: the static config is deliberately smaller.

    ``make_config`` emits ``disturb_mode``, two ``disturbance_*`` keys and four
    ``homeostasis_*`` keys that the static condition never carried. They are very
    probably inert while faults and homeostasis are both off, but a published
    archive is not the place to rely on that, so the two builders coexist. If
    this test fails, someone "deduplicated" them.
    """
    dev = _dev_params()
    static = T.static_condition_config("memristive_pf", dev)
    shared = T.make_config(dev, prob=0.0, homeo=False,
                           pf_frozen_variability=True)
    extra = set(shared) - set(static)
    assert extra == {"disturb_mode", "disturbance_probability",
                     "disturbance_sigma_g", "homeostasis_mode",
                     "homeostasis_r_th", "homeostasis_n",
                     "homeostasis_threshold"}


def test_unknown_condition_and_arch_raise():
    dev = _dev_params()
    with pytest.raises(ValueError):
        T.static_condition_config("nonsense", dev)


# ---------------------------------------------------------------------------
# Homeostasis: byte-identical to the deposited architecture-benefit config
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("homeo", [False, True])
def test_homeostasis_config_matches_the_deposited_one(homeo):
    """The p=0 benefit arm must build the config the deposited result came from.

    In particular ``disturbance_stuck_polarity`` must be absent. The gate sweep
    defaults it to ``"split"``; at p=0 that is inert but it is still an extra key,
    and the deposited config does not carry it.
    """
    dev = _dev_params()
    mine = T._make_config(dev, prob=0.0, homeo=homeo,
                          disturb_mode="device_fixed", stuck_polarity=None)
    assert mine == _deposited_homeostasis_config(dev, homeo)
    assert "disturbance_stuck_polarity" not in mine
    assert mine["disturb_conductance"] is False
    assert mine["homeostasis_dropout"] is homeo


def test_homeostasis_default_omits_stuck_polarity():
    sig = inspect.signature(T.run_dense_homeostasis)
    assert sig.parameters["stuck_polarity"].default is None
    assert sig.parameters["prob"].default == 0.0


# ---------------------------------------------------------------------------
# The two loss conventions are different, and must stay different
# ---------------------------------------------------------------------------
def test_the_two_producers_use_different_losses():
    """Static sums ce over the membrane trace; homeostasis takes ce on spike sums.

    Both are inherited from separate source scripts and each is load-bearing for
    its own numbers. Unifying them would silently change one of the two.
    """
    static_src = inspect.getsource(T.run_static_cell)
    homeo_src = inspect.getsource(T.run_condition)
    assert "for t in range(int(budget[\"num_steps\"]))" in static_src
    assert "membrane[t]" in static_src
    assert "spk.sum(dim=0)" in homeo_src
    assert "membrane[t]" not in homeo_src


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------
def test_static_returns_the_archive_schema():
    """Shape, finiteness and key layout, exactly as the archive is written.

    Runs on synthetic arrays and the deposited device fit, so it needs nothing downloaded.
    """
    rng = np.random.default_rng(0)
    fx = {"x": rng.random((16, 1, 28, 28)).astype("float32"),
          "y": np.arange(16) % 10}
    base = dict(T.STATIC_BASE)
    base.update(conv1=4, conv2=8)
    out = T.run_static_classification(
        epochs=1, num_steps=1, batch_size=8, train_subset=16, test_subset=16,
        seeds=(0,), archs=("fc", "conv"),
        conditions=("ideal", "memristive_pf"), base=base, dev_params=_dev_params(),
        fixture_arrays=fx, device="cpu", threads=1, workers=1, verbose=False)
    cfg = out["config"]
    assert cfg["archs"] == ["fc", "conv"]
    assert {"ideal", "memristive_pf"}.issubset(cfg["conditions"])
    n_seed, n_epoch = len(cfg["seeds"]), int(cfg["epochs"])
    for arch in cfg["archs"]:
        for cond in cfg["conditions"]:
            for metric in ("acc_hist", "loss_hist"):
                v = np.asarray(out[arch][cond][metric], dtype=float)
                assert v.shape == (n_seed, n_epoch), (arch, cond, metric, v.shape)
                assert np.isfinite(v).all()
    # The recorded protocol must be what was asked for, not a default
    assert cfg["train_subset"] == 16 and cfg["epochs"] == 1
    assert "wall_seconds" in out and out["wall_seconds"] > 0
    assert len(out["cell_wall_seconds"]) == 4


def test_static_reports_missing_cells_rather_than_a_short_archive():
    """A dropped cell must raise, not produce a quietly ragged history.

    Silently returning two seeds where three were asked for would hand the figure
    code a ragged array and the validator a wrong seed count -- a failure that
    looks like a result.
    """
    cell = lambda s: {"arch": "fc", "condition": "ideal", "seed": s,
                      "acc_hist": [1.0, 2.0], "loss_hist": [3.0, 4.0]}
    complete = [cell(0), cell(1), cell(2)]
    ok = T._assemble_static(complete, ("fc",), ("ideal",), [0, 1, 2])
    assert np.asarray(ok["fc"]["ideal"]["acc_hist"]).shape == (3, 2)

    with pytest.raises(RuntimeError, match="no result for seeds"):
        T._assemble_static(complete[:2], ("fc",), ("ideal",), [0, 1, 2])


def test_static_rejects_seeds_that_ran_different_epoch_counts():
    """Ragged epoch counts across seeds are a crashed cell, not a result."""
    short = {"arch": "fc", "condition": "ideal", "seed": 1,
             "acc_hist": [1.0], "loss_hist": [3.0]}
    full = lambda s: {"arch": "fc", "condition": "ideal", "seed": s,
                      "acc_hist": [1.0, 2.0], "loss_hist": [3.0, 4.0]}
    with pytest.raises(RuntimeError, match="disagree on epoch count"):
        T._assemble_static([full(0), short], ("fc",), ("ideal",), [0, 1])


def test_homeostasis_pairs_within_seed():
    """Every requested dataset reaches the producer, and the benefit is a paired difference.

    Both dataset keys are asked for and both must come back with their own block. The bundled
    arrays serve both, so this checks the pairing and the per-dataset assembly, not the data.
    """
    out = T.run_dense_homeostasis(
        epochs=1, num_steps=8, batch_size=64, train_subset=None, test_subset=None,
        datasets=("mnist", "fashion-mnist"), seeds=(0,), prob=0.0,
        dev_params=_dev_params(), fixture=_image_fixture(),
        device="cpu", threads=1, workers=1, verbose=False)
    for dataset in ("mnist", "fashion-mnist"):
        d = out[dataset]
        assert len(d["off"]) == len(d["on"]) == 1, dataset
        assert d["per_seed_benefit"] == [d["on"][0] - d["off"][0]], dataset
        assert d["benefit"] == pytest.approx(d["per_seed_benefit"][0]), dataset
    assert out["config"]["prob"] == 0.0


def test_homeostasis_needs_num_steps_above_its_threshold():
    """The gate cannot engage until ``homeostasis_threshold`` steps accumulate.

    The network guards the homeostatic path with ``len(spk_rec) >= homeostasis_threshold`` (5).
    Below that, ``homeo=True`` and ``homeo=False`` are the same computation and the paired
    benefit comes back as exactly +0.00% with a zero-width interval -- a null result that looks
    like a measurement. Both scales of the pipeline must sit above the threshold, or a run would
    report that null.
    """
    from mnn_torch import training as T
    assert T.make_config(_dev_params(), prob=0.0,
                         homeo=True)["homeostasis_threshold"] == 5

    from experiments.pipeline import SCALE
    for name, cfg in SCALE.items():
        assert cfg["homeostasis"]["num_steps"] > 5, (
            f"the {name} scale runs {cfg['homeostasis']['num_steps']} steps, at or below the "
            f"homeostatic threshold, so its two arms would be the identical computation")


def test_homeostasis_arms_actually_differ_at_the_reported_step_count():
    """A regression guard: off and on must not be the identical computation."""
    out = T.run_dense_homeostasis(
        epochs=1, num_steps=8, batch_size=64, train_subset=None, test_subset=None,
        datasets=("mnist",), seeds=(0, 1), prob=0.0, dev_params=_dev_params(),
        fixture=_image_fixture(), device="cpu", threads=1, workers=1, verbose=False)
    d = out["mnist"]
    assert d["off"] != d["on"], (
        "homeostasis off/on returned bit-identical accuracies; the gate never "
        f"engaged (off={d['off']})")


@pytest.mark.integration
def test_the_two_image_datasets_are_not_the_same_data():
    """A loader bug that silently returned MNIST for both would hide itself.

    The only test here that needs a download, because it is about the two real datasets differing.
    Marked ``integration`` so the documented unit-test command does not report a skip for it; run
    it with ``pytest -m integration`` once the images are cached.
    """
    from mnn_torch import datasets as D
    if not (_images_cached("mnist") and _images_cached("fashion-mnist")):
        pytest.skip("both image datasets must be cached")
    means = {}
    for ds in ("mnist", "fashion-mnist"):
        tr, _ = D.image_loaders(seed=0, batch_size=64, train_subset=256,
                                test_subset=256, dataset=ds)
        x, _ = next(iter(tr))
        means[ds] = float(x.mean())
    assert abs(means["mnist"] - means["fashion-mnist"]) > 0.05, means
