"""Deployment Studio: package trained models as runnable services."""
from __future__ import annotations

from typing import Any

from .bundle import TARGETS, generate_bundle, list_bundle_files, slugify

DEPLOYMENT_TARGETS = [
    {"key": "fastapi", "label": "FastAPI service", "ready": True,
     "description": "A /predict API with a Dockerfile, pinned requirements, a README and a smoke test."},
    {"key": "streamlit", "label": "Streamlit demo", "ready": True,
     "description": "An interactive web form for trying the model, with a Dockerfile."},
    {"key": "monitoring", "label": "Drift monitoring", "ready": False,
     "description": "Compare live inputs against the training data (KS test, PSI). Planned."},
]


def catalog() -> dict[str, Any]:
    return {"targets": DEPLOYMENT_TARGETS}


__all__ = ["TARGETS", "catalog", "generate_bundle", "list_bundle_files", "slugify"]
