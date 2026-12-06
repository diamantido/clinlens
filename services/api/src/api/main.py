"""Inference service. Run: uv run uvicorn api.main:app --reload (after adding uvicorn)."""

from fastapi import FastAPI

app = FastAPI(title="clinlens x-ray triage")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# TODO(week 7): POST /predict that accepts a PNG/JPEG, checks type and size,
#               runs the ONNX model and returns {"pneumonia_probability": float}.
