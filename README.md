# clinlens

Learning projects in biomedical machine learning, built and deployed end to end.
**Not a medical device. Do not use for diagnosis.**

| Project | Status |
| --- | --- |
| `packages/xray`: chest X-ray pneumonia triage (PneumoniaMNIST) | Week 1 |

## Setup (Windows, Git Bash)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo root:

```bash
uv sync --all-packages          # creates .venv and installs every package
uv run python -m xray.explore   # downloads PneumoniaMNIST (~4 MB) into data/
uv run python -m xray.baseline  # writes reports/baseline.json
uv run pytest
```

Always run from the repo root, so `data/` and `reports/` land in one place.

## Layout

```
packages/core/      shared code: seeding, metrics, calibration
packages/xray/      x-ray project: data, models, train, evaluate
services/api/       FastAPI inference service + Dockerfile
services/web/       UI (week 7)
notebooks/          exploration only, never imported
reports/            metrics, figures, model card (committed)
tests/              mirrors packages/ and services/
infra/              deploy config (week 10)
.github/workflows/  CI
```

## Week 1 (about 5 hours)

Done when `reports/baseline.json` holds a validation AUROC and the TODOs in
`xray/explore.py` and `xray/baseline.py` are finished. Answer in your notes:

1. What fraction of each split is pneumonia? Why does that make accuracy a poor metric?
2. Why pick `C` on validation and not on test?
3. What population did these X-rays come from, and who would this model fail for?
