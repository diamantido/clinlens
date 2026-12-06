"""Week 1, part 1: look at the data before modelling it.

Run from the repo root: uv run python -m xray.explore
"""

import matplotlib.pyplot as plt

from xray.data import load_split

for split in ("train", "val", "test"):
    X, y = load_split(split)
    print(f"{split:5s} images={X.shape} pneumonia_rate={y.mean():.2f}")

train_X, train_y = load_split("train")
fig, axs = plt.subplots(4, 4, figsize=(16, 16))
for i, (img, lbl) in enumerate(zip(train_X, train_y, strict=True)):
    if i >= 16:
        break
    ax = axs[i // 4][i % 4]
    ax.imshow(img, cmap="gray")
    ax.set_title(lbl)

fig.savefig("reports/samples.png")


fig, axs = plt.subplots(1, 2, figsize=(8, 4))
mask_y = train_y == 1

for i in [0, 1]:
    ax = axs[i]
    ax.imshow(train_X[train_y == i].mean(axis=0), cmap="gray")
    ax.set_title(i)

fig.savefig("reports/samples_mean.png")
