"""Mnn-Torch: memristive and volatile-synapse spiking networks in PyTorch.

Seven modules, each named for what it holds:

  ``devices``     the measured SiO_x device: multistate loading, the Poole--Frenkel
                  conduction model and its per-device variability, the stuck-fault
                  disturbances, and the memristive crossbar layers built on them.
  ``volatile``    the volatile-synapse primitive: a measured relaxation used as a fading
                  synaptic state that carries information across an input-free interval.
  ``networks``    the spiking architectures and their neurons.
  ``training``    the declared training protocols and campaigns.
  ``datasets``    dataset resolution, caching and spike encoding.
  ``archives``    where canonical evidence lives and how it is read; the write guard.
  ``estimators``  the statistics the results are quoted with.

Figure style and figure I/O are deliberately not here. They live in
``tools/plotting/common.py``, outside the installed package, because they are how results
are presented rather than how they are produced.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mnn-torch")
except PackageNotFoundError:                                        # Pragma: no cover
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError

from . import archives, datasets, devices, estimators, networks, training, volatile
from .archives import (ARCHIVES, archive, archive_dir, data_dir, device_data_mat, load_result,
                       repo_root, results_dir, save_result)
from .datasets import (SPEC, batches, encode, ensure_images, ensure_mnist,
                       image_loaders, load_arrays, load_encoded, mnist_loaders)
from .devices import (HomeostasisDropout, HomeostaticRegulariser, MemristiveConv2d,
                      MemristiveLinearLayer, clean_experimental_data,
                      compute_PooleFrenkel_current_torch,
                      compute_PooleFrenkel_parameters,
                      compute_PooleFrenkel_regression_parameters,
                      load_SiOx_curves, load_SiOx_multistate,
                      sample_PooleFrenkel_parameters_torch)
from .networks import MCSNN, MSNN, BaseSNN, LayerBuilder
from .training import (dose_response, gate_homeostasis_sweep, isolate_collapse,
                       precompute_device_params, run_condition)
from .volatile import (ITO_REFERENCE, KohlrauschTrace, TransientProfile, VolatileSynapse,
                       fit_kww, holdout_validate, ito_reference_profile,
                       kohlrausch_modes)

__all__ = [
    "__version__",
    # Modules
    "archives", "datasets", "devices", "estimators", "networks", "training", "volatile",
    # Devices: the measured SiO_x device and the crossbar layers over it
    "load_SiOx_multistate", "load_SiOx_curves", "clean_experimental_data",
    "compute_PooleFrenkel_parameters", "compute_PooleFrenkel_regression_parameters",
    "compute_PooleFrenkel_current_torch", "sample_PooleFrenkel_parameters_torch",
    "MemristiveLinearLayer", "MemristiveConv2d",
    "HomeostasisDropout", "HomeostaticRegulariser",
    # Volatile: a measured relaxation as a fading synaptic state
    "TransientProfile", "fit_kww", "kohlrausch_modes", "KohlrauschTrace",
    "VolatileSynapse", "holdout_validate", "ito_reference_profile", "ITO_REFERENCE",
    # Networks
    "MSNN", "MCSNN", "BaseSNN", "LayerBuilder",
    # Training
    "run_condition", "gate_homeostasis_sweep", "dose_response", "isolate_collapse",
    "precompute_device_params",
    # Datasets
    "mnist_loaders", "image_loaders", "ensure_mnist", "ensure_images", "load_arrays",
    "encode", "load_encoded", "batches", "SPEC",
    # Archives
    "ARCHIVES", "archive", "archive_dir", "repo_root", "data_dir", "results_dir",
    "device_data_mat", "save_result", "load_result",
]
