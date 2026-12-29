"""PlatonicFM: calibrated representational alignment across single-cell foundation models.

Two decoupled halves joined by an on-disk embedding store:

* extraction (``platonic_align.embeddings.adapters``) runs inside per-model environments,
* analysis (``platonic_align.metrics``, ``platonic_align.calibration``, ``platonic_align.analysis``)
  runs anywhere with torch.
"""

__version__ = "0.1.0"
