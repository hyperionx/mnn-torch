# mnn-torch

Simulation code and recorded data for spiking networks whose synapses carry a measured memristive
device response: a steady-state one, and a volatile one that fades over seconds.

`data/` holds the recorded data: the measured device traces, the training results and the
delayed-classification results, each with the axes it varies over. The code is the library those
results came from, the plotting that turns them into figures, and the training pipeline.

## Getting started

```bash
uv sync                                    # library, plotting, training code (PyTorch included)
uv run python tools/reproduce.py           # the figures and reported summaries, from data/
```

That second command trains nothing and needs no dataset: if it passes, the code and the data agree.

`uv sync` installs no extras, so ask for what you need — or `pip install -e ".[test,notebooks]"`:

| extra | for |
|---|---|
| `test` | the unit tests — `uv run pytest -q` |
| `notebooks` | opening the notebooks — `uv run jupyter lab notebooks/` |
| `datasets` | downloading the datasets — **both** training profiles need it |

## Three profiles

| profile | inputs | trains | reportable |
|---|---|---|---|
| `archived` (default) | `data/` only | no | yes — these are the recorded results |
| `reduced` | small prepared subsets | yes, in about a minute | no |
| `published` | the full splits | yes, in hours | yes — as a fresh run of its own |

```bash
uv run python tools/reproduce.py             # archived: no dataset needed

uv sync --extra datasets                     # both training profiles need this
uv run python tools/prepare_data.py reduced
uv run python tools/reproduce.py reduced

uv run python tools/prepare_data.py published
uv run python tools/reproduce.py published geometry   # check the caches
uv run python tools/reproduce.py published
```

**Both training profiles need `prepare_data.py` first.** The datasets are third-party and none is
distributed here, so `reproduce.py` never reaches the network: it either finds prepared inputs or
names the command that builds them.

**`prepare_data.py` builds four of the five datasets automatically. DVS128 Gesture must be fetched
by hand** — tonic's download URL for it is dead, so the command stops on it and prints the two
archive names, their checksums and where to put them. See [Datasets](#datasets). The other four
build first and are kept, so nothing is lost. To run everything that does not depend on it
meanwhile:

```bash
uv run python tools/reproduce.py reduced geometry static homeostasis kernel_fit \
    substitution_nmnist all_volatile_nmnist all_volatile_shd
```

The `geometry` gate checks only the datasets the stages in a given run read, so naming stages this
way needs no DVS Gesture present.

**`reduced` and `published` are the same pipeline** — same stages, same drivers, same output
schema. The only difference is `SCALE` in `tools/experiments/pipeline.py`: the inputs each stage
gets, and how many seeds, epochs and delays it runs. Every full-scale setting there is the recorded
one, from `data/static.json`, the delay instrument's `PROTOCOL`, and `breadth_cohort.SEEDS`.

`published` is a fresh run, not a replay: its numbers are its own and will not match the recorded
ones exactly. Reproducing those is `archived`'s job.

**Only `archived` draws figures**, because the figure code reads the deposited archives. `reduced`
and `published` write their run outputs under `outputs/<profile>/`; `pipeline.json` summarises the
complete run. Nothing writes into `data/`.

## The pipeline

Eight stages, run in this order by both `reduced` and `published`:

| stage | driver |
|---|---|
| `geometry` | the inputs against the dataset registry |
| `static` | `training.run_static_classification` — both architectures, ideal and Poole-Frenkel |
| `homeostasis` | `training.run_dense_homeostasis` — the paired regulariser-off/on benefit |
| `kernel_fit` | `volatile.fit_kww` — the stretched exponential, refitted to the measured traces |
| `substitution_nmnist` | `tools/profile_matched.py` — train, freeze, replay under each decay kernel, both architectures |
| `all_volatile_nmnist`, `all_volatile_shd`, `all_volatile_dvsgesture` | `tools/breadth_cohort.py` — every synaptic layer volatile, cleared layer by layer |

Each experiment runs on the datasets it is deposited on. The substitution archive carries no dataset
axis and its reportable cohorts are `mcsnn|F` and `msnn|F`, so a default run replays kernels on
N-MNIST alone; `all_volatile` is deposited on all three, its `matched_v2` cohort being the SHD and
DVS128 Gesture pair. `substitution_shd` and `substitution_dvsgesture` are registered and run when
named, and reproduce nothing deposited.

`geometry` is a **gate**: missing or wrongly shaped inputs stop the run there rather than after
hours of training. Each stage's controls run inside it — `all_volatile` asserts the clearing
identity per delay, `substitution` the realised 4.0725 s hold. Run a subset by naming it:
`python tools/reproduce.py reduced static homeostasis`.

## What is in `data/`

| archive | holds |
|---|---|
| `device` | the measured multistate sweeps, the conduction model fitted over the screened states, and the ITO relaxation traces the volatile kernel comes from |
| `static` | training with the measured nonidealities against an ideal control, and the paired firing-rate homeostasis result |
| `substitution` | networks replayed under different relaxation kernels, with their controls and endpoints |
| `all_volatile` | networks in which every synaptic layer is volatile, and what clearing state layer by layer costs |
| `datasets.json` | the public event datasets: how each frame cache is binned and what it holds |

Each `.npz` carries dense arrays; the `.json` beside it names their axes, and marks any sparsity
with its reason, so a cell that was never measured is never a zero.

There is no stored ledger of results: every number a figure or a notebook sentence quotes is
computed from these arrays by `tools/quantities.py`, and the unit tests pin several directly.

## Notebooks

Three, one per subject: `01_static`, `02_retention`, `03_spiking`. Each displays every figure it
owns inline, saves that same object under `figures/`, and follows each measurement figure with a
sentence computed from the arrays when the cell runs. **They train nothing** — training is
`tools/reproduce.py reduced` or `published`.

```bash
uv sync --extra notebooks && uv run jupyter lab notebooks/
```

## Datasets

**No third-party dataset samples are distributed with this package.** MNIST, Fashion-MNIST,
N-MNIST, SHD and DVS128 Gesture each carry their own upstream terms, which this project's MIT
licence does not grant. `tools/prepare_data.py` downloads them from their own sources into
`~/.cache/mnn-torch` — outside the tree, and never copied back into it.

`archived` needs none of them. See **[THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md)** for each source,
its terms and the selection rules; `--list` prints what a command would build, and where:

```bash
uv sync --extra datasets
uv run python tools/prepare_data.py reduced --list
```

The subsets are defined by a rule, not by a stored list of indices: images take the first 100
training and 50 test examples of each class; the event datasets take the first 20 test examples of
each class, split 12 train / 8 test. `data/datasets.json` keeps the preprocessing dimensions — bin
counts, frame geometry, class counts — which describe the transformation rather than the data.

| cache | frame shape | binning | `published` train | test | read densely or convolutionally |
|---|---|---|---|---|---|
| `nmnist_frames.npz` | 8x2x17x17 | 8 bins, 17x17 at spatial_factor 0.5 | 10000 | 5000 | both |
| `shd_frames.npz` | 50x700 | 50 bins, 700 channels | 6000 | 2000 | densely |
| `dvsgesture_frames.npz` | 12x2x32x32 | 12 bins, 32x32 | 1176 | 288 | convolutionally |

**DVS128 Gesture must be fetched by hand**: tonic 1.6.0's URL for it is dead. `prepare_data.py`
prints the two archive names, their checksums and where to put them. Its stages cannot run until it
is supplied; nothing else is affected, because the geometry gate checks only the datasets the
stages in that run read.

Frames are `uint8` and **binary** (presence per bin per channel, not counts), bit-packed with
`numpy.packbits`, which the loader reverses; the loader applies `10*log1p(x)/log(256)` on read, and
that encoding is not stored. The `geometry` stage checks whatever it finds against the registry
before anything trains.

## Scope

The device records come from single contacts measured in single sessions, so their spread bounds
repeatability within a session and says nothing about variation between devices. The networks are
simulated. No classification was performed in hardware. Where a result depends on a criterion, a
readout rule or a delay grid, that dependence is a property of the measurement and is reported
with it.
