"""Week 1, part 1: look at the data before modelling it.

Run from the repo root: uv run python -m xray.explore
"""
from xray.data import load_split

for split in ("train", "val", "test"):
    X, y = load_split(split)
    print(f"{split:5s} images={X.shape} pneumonia_rate={y.mean():.2f}")

# TODO(you): save a 4x4 grid of sample images, half normal, half pneumonia,
#            to reports/samples.png (matplotlib: plt.subplots, imshow, cmap="gray").
# TODO(you): plot the mean "normal" image next to the mean "pneumonia" image.
#            What differs? Could a model cheat on something that isn't the lung?
