"""Week 1, part 2: a pixel-level logistic regression baseline.

Run from the repo root: uv run python -m xray.baseline
Every later model has to beat the number this prints.
"""
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from clinlens_core.repro import set_seed
from xray.data import load_split


def prep(X):
    """Flatten 28x28 to 784 features and scale to [0, 1]."""
    return X.reshape(len(X), -1) / 255.0


set_seed(0)
X_train, y_train = load_split("train")
X_val, y_val = load_split("val")

model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(prep(X_train), y_train)
val_auroc = roc_auc_score(y_val, model.predict_proba(prep(X_val))[:, 1])
print(f"validation AUROC: {val_auroc:.3f}")

# TODO(you): try C in [0.01, 0.1, 1] and keep the best on *validation*.
# TODO(you): only then score the test split once, and add "test_auroc" below.
Path("reports").mkdir(exist_ok=True)
Path("reports/baseline.json").write_text(json.dumps({"val_auroc": round(val_auroc, 4)}, indent=2))
