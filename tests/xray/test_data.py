from pathlib import Path

import pytest

from xray.data import load_split

needs_data = pytest.mark.skipif(
    not Path("data/pneumoniamnist.npz").exists(),
    reason="run `uv run python -m xray.explore` once to download the data",
)


@needs_data
def test_shapes_and_labels():
    X, y = load_split("val")
    assert X.ndim == 3 and X.shape[1:] == (28, 28)
    assert len(X) == len(y)
    assert set(y) == {0, 1}


def test_rejects_unknown_split():
    with pytest.raises(ValueError):
        load_split("training")
