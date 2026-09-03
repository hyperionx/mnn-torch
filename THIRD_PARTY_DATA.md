# Third-party datasets

> No third-party dataset samples are distributed with this package. Preparation commands download
> them from their respective sources, after which each dataset remains subject to its upstream
> terms.

The MIT licence in `LICENSE` covers this project's code and its own recorded data — the measured
device traces and the training and delayed-classification results in `data/`. It does not and cannot
grant any right over the datasets below.

## What the training profiles use

| Dataset | Downloader | Upstream source and terms |
|---|---|---|
| MNIST | `torchvision.datasets.MNIST` | the MNIST source Torchvision selects — see [`torchvision/datasets/mnist.py`](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) |
| Fashion-MNIST | `torchvision.datasets.FashionMNIST` | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist), MIT — the MIT terms must travel with any redistributed copy, which is one reason this package redistributes none ([licence](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)) |
| N-MNIST | `tonic.datasets.NMNIST` | the dataset accompanying Orchard et al., *Converting Static Image Datasets to Spiking Neuromorphic Datasets Using Saccades* ([arXiv](https://arxiv.org/html/1507.07629v1), [Front. Neurosci.](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2015.00437/full)) |
| SHD | `tonic.datasets.SHD` | [Zenke Lab](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/), CC BY 4.0 |
| DVS128 Gesture | `tonic.datasets.DVSGesture` | [IBM Research](https://www.research.ibm.com/dvsgesture/) |

Consult each source for its own citation requirements and terms of use before publishing anything
derived from it.

All five are used. The pipeline has a stage per event dataset, on the architecture each admits:
N-MNIST and DVS128 Gesture are read convolutionally, SHD densely — a 700-channel stream has no
spatial structure for a convolution to use.

### DVS128 Gesture needs fetching by hand

As of tonic 1.6.0 its download URL returns nothing, so `prepare_data.py` stops and tells you exactly
what to supply rather than failing obscurely. Put either the archives or the extracted data where
tonic looks, under `<cache>/raw/DVSGesture/`:

| file | md5 | tonic fetches it from |
|---|---|---|
| `ibmGestureTest.tar.gz` | `56070e45dadaa85fff82e0fbfbc06de5` | `https://figshare.com/ndownloader/files/38020584` |
| `ibmGestureTrain.tar.gz` | `3a8f0d4120a166bac7591f77409cb105` | `https://figshare.com/ndownloader/files/38022171` |

Extracted data works too: tonic walks `<cache>/raw/DVSGesture/{ibmGestureTest,ibmGestureTrain}` for
`*.npy`. The underlying dataset is IBM's, linked in the table above; the two archives are tonic's
repackaging of it, and the checksums let you confirm whatever you obtain is that repackaging.

Until it is supplied, the DVS Gesture stages cannot run. The others are unaffected — the geometry
gate checks only the datasets the stages in **that** run read, so
`reproduce.py reduced substitution_shd all_volatile_shd` works with no DVS Gesture present.

## How they are obtained

```bash
uv sync --extra datasets
uv run python tools/prepare_data.py reduced      # or: published
```

The downloaders write into `~/.cache/mnn-torch` — outside this package — or wherever
`MNN_DATA_CACHE` points. Nothing is ever copied back into the tree, and `.gitignore` and the
packaging step both exclude anything built from a downloaded dataset.

Downloading is a separate, explicit command. `tools/reproduce.py` never reaches the network: a run
either finds prepared inputs or tells you which command builds them.

## What is built locally, and by what rule

The subsets are defined by a rule rather than by a stored list of indices, so nothing about which
examples were selected has to be distributed:

| profile | selection |
|---|---|
| `reduced`, images | the first **100 training** and first **50 test** examples of each class |
| `reduced`, events | the first **20 test** examples of each class; the first **12** become reduced training data, the remaining **8** reduced test data |
| `published`, events | the first N of each official split, at the counts `data/datasets.json` declares |

`data/datasets.json` keeps the preprocessing dimensions — bin counts, frame geometry, channel
counts, class counts — which is a description of the transformation, not dataset content. The
downloader versions are pinned in `pyproject.toml` (`torchvision`, and `tonic==1.6.0` in the
`datasets` extra), so the same rule applied to the same upstream data gives the same subset.
