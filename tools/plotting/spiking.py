"""Spiking -- the three figures of the third notebook.

Each producer is kept in its own private module rather than merged into this one. All three
define ``build()`` and two define ``audit()``, so a merge would have collided on the names
that matter most; and each was authored as a standalone script with its own local vocabulary
of drawing helpers. Delegating keeps that code untouched and this file readable:

  ``pretrain_map_freeze``      how training, mapping and the frozen comparison are separated
  ``frozen_substitution``      accuracy against imposed delay, per kernel, in the frozen system
  ``frozen_substitution_compact``  the same figure, in the compact layout
  ``intervention``             what the all-layer networks need in order to classify after a delay

The names here are the ones the figure registry uses; the modules keep the names they were
written under, so their internal cross-references still read correctly.
"""
from __future__ import annotations


def pretrain_map_freeze():
    """Training, mapping and the frozen comparison, as three separated stages."""
    from . import _protocol
    return _protocol.build()


def frozen_substitution():
    """Accuracy against imposed input-free delay, per relaxation kernel."""
    from . import _delayed_accuracy
    out = _delayed_accuracy.build()
    return out[0] if isinstance(out, tuple) else out


def frozen_substitution_compact():
    """The compact layout of :func:`frozen_substitution`.

    One preparation, two layouts. Both entry points call ``_delayed_accuracy._render`` on the
    same ``prepare()``, so every gate has already run and every number drawn is the same
    object; the pair differs only in the presentation entries of ``_delayed_accuracy.LAYOUTS``.
    """
    from . import _delayed_accuracy
    out = _delayed_accuracy.build_compact()
    return out[0] if isinstance(out, tuple) else out


def intervention():
    """What the frozen all-layer networks need in order to classify after a delay."""
    from . import _intervention
    out = _intervention.build()
    return out[0] if isinstance(out, tuple) else out
