"""Load PneumoniaMNIST splits as numpy arrays."""

from pathlib import Path

import numpy as np
from medmnist import PneumoniaMNIST

DATA_DIR = Path("data")  # relative to where you run from: the repo root


def load_split(split: str, size: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Return (images, labels) for 'train', 'val' or 'test'.

    images: uint8, shape (n, size, size). labels: int, shape (n,), 1 = pneumonia.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split: {split!r}")
    DATA_DIR.mkdir(exist_ok=True)
    fname = "pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz"
    # Download once from Zenodo; after that, work offline.
    download = not (DATA_DIR / fname).exists()
    ds = PneumoniaMNIST(split=split, size=size, download=download, root=str(DATA_DIR))
    return ds.imgs, ds.labels.ravel().astype(int)
