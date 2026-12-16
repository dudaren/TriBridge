import os
import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # cudnn.deterministic alone is not enough. The neighborhood means are
    # scatter reductions whose CUDA kernels use atomics and reorder the
    # additions between runs, so two runs of the same seed agreed only to
    # about 1e-7 until this was switched on.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


REQUIRED = {"torch": "2.5.1", "numpy": "2.2.", "scipy": "1.15."}


def assert_environment():
    """Fail loudly when the wrong interpreter is used.

    Scripts take the interpreter from ``$PY``, which is deliberately not
    hardcoded, so this is the check that catches a wrong environment
    instead of a path.
    """
    import numpy
    import scipy
    found = {"torch": torch.__version__, "numpy": numpy.__version__,
             "scipy": scipy.__version__}
    bad = [f"{k}: need {v}*, found {found[k]}"
           for k, v in REQUIRED.items() if not found[k].startswith(v)]
    if bad:
        raise RuntimeError(
            "Wrong Python environment for these experiments.\n  "
            + "\n  ".join(bad)
            + "\nSee README for the environment this repository expects.")


def get_device() -> torch.device:
    assert_environment()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Experiments must run on GPU. "
            "Refusing to fall back to CPU silently."
        )
    device = torch.device("cuda:0")
    print(f"[device] using {device}, GPU = {torch.cuda.get_device_name(0)}")
    return device
