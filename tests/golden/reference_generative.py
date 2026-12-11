"""The Stage 2 model of the reference, loaded beside the rewritten package, for the goldens of the experiments.

Both packages are named ``gestaltheart``.  ``load_reference_denoiser`` imports the reference package first, moves
its modules to the name ``gestaltheart_reference`` in ``sys.modules`` and then lets the rewritten package be imported
normally; the reference objects keep the modules they were built with.  Call it before anything imports the
rewritten ``gestaltheart`` (in a test module: at import time, before the imports of the rewrite), or in a separate
process.

The returned model is called as ``model(x, sigma, condition, target)``, the denoiser of
``gestaltheart.generative.sampler.sample``.  It stands in for the rewritten generative model until that exists.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


def load_reference_denoiser(reference: str | Path, checkpoint: str | Path, device: str | torch.device = "cpu"):
    """The EMA model of a Stage 2 checkpoint (``best_gen.pt``) of the reference, in eval mode, frozen."""
    if "gestaltheart" in sys.modules and "gestaltheart_reference" not in sys.modules:
        loaded = Path(sys.modules["gestaltheart"].__file__).resolve()
        if not loaded.is_relative_to(Path(reference).resolve()):
            raise RuntimeError("the rewritten gestaltheart is already imported: load the reference model first")
    saved_path = list(sys.path)
    sys.path.insert(0, str(Path(reference).resolve()))
    dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
    try:
        from gestaltheart.evaluation.sampling_common import load_denoiser

        model = load_denoiser(Path(checkpoint), torch.device(device))
    finally:
        sys.path[:] = saved_path
        sys.dont_write_bytecode = dont_write
        for name in [name for name in sys.modules if name == "gestaltheart" or name.startswith("gestaltheart.")]:
            sys.modules["gestaltheart_reference" + name[len("gestaltheart") :]] = sys.modules.pop(name)
    return model
