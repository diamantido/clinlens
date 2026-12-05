import numpy as np

from clinlens_core.repro import set_seed


def test_seed_is_repeatable():
    set_seed(1)
    a = np.random.rand(3)
    set_seed(1)
    assert np.array_equal(a, np.random.rand(3))
