"""Reproducibility helpers."""

import random

import numpy as np


def set_seed(seed: int = 0) -> None:
    """Seed Python and NumPy. TODO(week 2): also seed torch here."""
    random.seed(seed)
    np.random.seed(seed)
