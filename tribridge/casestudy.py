"""Input location and standardization for the insurance design in cr/case_cr.py."""

import pathlib

import numpy as np

DATA = (pathlib.Path(__file__).parent.parent / "data" / "cai2015" /
        "dataverse_files (1)" / "Social_Networks_Insurance_Replication" /
        "Data")


def _z(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    x = np.where(np.isnan(x), m, x)
    return (x - x.mean()) / (x.std() + 1e-8)
