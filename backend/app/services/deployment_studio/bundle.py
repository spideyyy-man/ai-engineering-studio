"""Package a trained ML model as a runnable service bundle.

A bundle is a folder (and a .zip of it) that runs anywhere without AI
Engineering Studio: the pickled pipeline, a FastAPI service or Streamlit demo,
requirements pinned to the versions the model was trained with, a Dockerfile,
a README and a sample request.
"""
from __future__ import annotations

import json
import keyword
import math
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import pandas as pd

from ..codegen import render_template
from ..codegen.engine import TEMPLATES_DIR

TARGETS = ("fastapi", "streamlit")
STREAMLIT_VERSION = "1.67.0"
MAX_OPTIONS = 20  # categorical columns with up to this many values get a dropdown

# Files the UI may show inline (text, and small enough to read).
TEXT_SUFFIXES = {".py", ".txt", ".md", ".json", ""}
PREVIEW_LIMIT = 200_000


def slugify(text: str, default: str = "model-service") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:60].strip("-") or default


def _pkg_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _python_identifier(name: str, used: set[str]) -> str:
    ident = re.sub(r"\W+", "_", str(name)).strip("_") or "feature"
    # Digits can't start a name, and Pydantic reserves the "model_" prefix.
    if ident[0].isdigit() or ident.startswith("model_"):
        ident = f"f_{ident}"
    if keyword.iskeyword(ident):
        ident = f"{ident}_"
    base, i = ident, 2
    while ident in used:
        ident = f"{base}_{i}"
        i += 1
    used.add(ident)
    return ident


def _native(value: Any) -> Any:
    """numpy / pandas scalars -> plain Python, NaN -> None."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def build_feature_schema(feature_columns: list[str], df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Describe each feature: Python type for the API, an example value, and
    dropdown options for small categorical columns."""
    example_row: dict[str, Any] = {}
    if df is not None:
        present = [c for c in feature_columns if c in df.columns]
        complete = df[present].dropna()
        if not complete.empty:
            example_row = complete.iloc[0].to_dict()
        else:
            example_row = {c: df[c].dropna().iloc[0] for c in present if df[c].notna().any()}

    used: set[str] = set()
    schema = []
    for name in feature_columns:
        series = df[name] if df is not None and name in df.columns else None
        if series is not None and pd.api.types.is_bool_dtype(series):
            py_type = "bool"
        elif series is not None and pd.api.types.is_numeric_dtype(series):
            py_type = "float"
        else:
            py_type = "str"

        example = _native(example_row.get(name))
        if example is not None:
            example = float(example) if py_type == "float" else bool(example) if py_type == "bool" else str(example)

        options = None
        if py_type == "str" and series is not None:
            uniques = series.dropna().astype(str).unique()
            if 0 < len(uniques) <= MAX_OPTIONS:
                options = sorted(uniques.tolist())

        schema.append({
            "name": str(name),
            "py_name": _python_identifier(name, used),
            "py_type": py_type,
            "dtype": str(series.dtype) if series is not None else "unknown",
            "example": example,
            "options": options,
        })
    return schema


def pinned_requirements(target: str, algorithm: str) -> list[str]:
    """Pin the libraries the pickle needs to the exact versions it was saved
    with, plus the serving framework."""
    names = ["scikit-learn", "pandas", "numpy", "scipy", "joblib"]
    if algorithm.startswith("xgboost"):
        names.append("xgboost")
    if algorithm.startswith("lightgbm"):
        names.append("lightgbm")
    if target == "fastapi":
        names += ["fastapi", "uvicorn", "pydantic"]
    lines = []
    for n in names:
        v = _pkg_version(n)
        lines.append(f"{n}=={v}" if v else n)
    if target == "streamlit":
        lines.append(f"streamlit=={STREAMLIT_VERSION}")
    return lines


def _fmt_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def generate_bundle(
    *,
    out_dir: Path,
    target: str,
    service_name: str,
    model_pickle: Path,
    algorithm: str,
    model_info: dict[str, Any],
    dataset_name: str,
    dataset_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Write the bundle into ``out_dir/<slug>/`` and zip it. Returns a summary."""
    if target not in TARGETS:
        raise ValueError(f"unknown target '{target}' (choose one of: {', '.join(TARGETS)})")
    if not model_pickle.is_file():
        raise ValueError("the model file is missing on disk; retrain the model and try again")

    slug = slugify(service_name)
    title = service_name.strip() or slug
    # Files go in a short "bundle" folder (the friendly slug is only used inside
    # the zip), which keeps paths under Windows' 260-character limit.
    bundle_dir = out_dir / "bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    task = model_info.get("task") or "classification"
    features = build_feature_schema(list(model_info.get("feature_columns") or []), dataset_df)
    metrics = {k: v for k, v in (model_info.get("metrics") or {}).items() if isinstance(v, (int, float))}
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"

    for f in features:
        f["name_literal"] = json.dumps(f["name"])
        f["example_literal"] = repr(f["example"]) if f["example"] is not None else ""
        f["options_literal"] = repr(f["options"]) if f["options"] else ""
        f["option_index"] = (
            f["options"].index(f["example"]) if f["options"] and f["example"] in f["options"] else None
        )

    meta = {
        "service": title,
        "task": task,
        "algorithm": model_info.get("algorithm_label") or algorithm,
        "target": model_info.get("target_column"),
        "features": [{"name": f["name"], "type": f["py_type"]} for f in features],
        "metrics": metrics,
        "trained_on": dataset_name,
        "n_train": model_info.get("n_train"),
        "generated_at": generated_at,
        "generated_by": "AI Engineering Studio",
    }
    ctx = {
        "target": target,
        "slug": slug,
        "service_title": title,
        "service_title_literal": json.dumps(title),
        "caption_literal": json.dumps(
            f"{meta['algorithm']} ({task}) trained on {dataset_name}. Generated by AI Engineering Studio."
        ),
        "algorithm_label": meta["algorithm"],
        "task": task,
        "target_column": model_info.get("target_column"),
        "dataset_name": dataset_name,
        "n_train": model_info.get("n_train") or "?",
        "n_test": model_info.get("n_test") or "?",
        "features": features,
        "feature_names_literal": repr([f["name"] for f in features]),
        "feature_names_md": ", ".join(f"`{f['name']}`" for f in features) or "none",
        "metadata_literal": repr(meta),
        "metrics_md": [(k, _fmt_metric(v)) for k, v in metrics.items()],
        "generated_at": generated_at,
        "python_version": python_version,
        "needs_libgomp": algorithm.startswith(("xgboost", "lightgbm")),
    }

    files: dict[str, str] = {
        "README.md": render_template("deployment/README.md.j2", ctx),
        "Dockerfile": render_template("deployment/Dockerfile.j2", ctx),
        "requirements.txt": "\n".join(pinned_requirements(target, algorithm)) + "\n",
        "estimators.py": (TEMPLATES_DIR / "deployment" / "estimators.py").read_text(encoding="utf-8"),
        ".dockerignore": "__pycache__/\n*.pyc\n.venv/\n.pytest_cache/\ntest_service.py\n",
    }
    sample = {"instances": [{f["name"]: f["example"] for f in features}]}
    if target == "fastapi":
        files["main.py"] = render_template("deployment/service_main.py.j2", ctx)
        files["test_service.py"] = render_template("deployment/test_service.py.j2", ctx)
    else:
        files["streamlit_app.py"] = render_template("deployment/streamlit_app.py.j2", ctx)
    files["sample_request.json"] = json.dumps(sample, indent=2) + "\n"

    for name, content in files.items():
        (bundle_dir / name).write_text(content, encoding="utf-8", newline="\n")
    shutil.copyfile(model_pickle, bundle_dir / "model.pkl")

    zip_path = out_dir / f"{slug}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(bundle_dir.iterdir()):
            zf.write(path, arcname=f"{slug}/{path.name}")

    return {
        "slug": slug,
        "title": title,
        "bundle_dir": str(bundle_dir),
        "zip_path": str(zip_path),
        "features": [{k: f[k] for k in ("name", "py_type", "dtype", "example", "options")} for f in features],
        "sample_request": sample,
        "metadata": meta,
    }


def list_bundle_files(bundle_dir: Path) -> list[dict[str, Any]]:
    """Files in a bundle, with the text content of the readable ones."""
    out = []
    if not bundle_dir.is_dir():
        return out
    order = ["main.py", "streamlit_app.py", "requirements.txt", "Dockerfile", "README.md",
             "sample_request.json", "estimators.py", "test_service.py", ".dockerignore", "model.pkl"]
    paths = sorted(bundle_dir.iterdir(), key=lambda p: (order.index(p.name) if p.name in order else 99, p.name))
    for p in paths:
        size = p.stat().st_size
        readable = (p.suffix in TEXT_SUFFIXES or p.name in ("Dockerfile", ".dockerignore")) and size <= PREVIEW_LIMIT
        out.append({
            "path": p.name,
            "size_bytes": size,
            "content": p.read_text(encoding="utf-8", errors="replace") if readable and p.name != "model.pkl" else None,
        })
    return out
