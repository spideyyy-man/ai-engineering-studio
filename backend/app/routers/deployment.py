"""Tab 6: Deployment Studio. Package a trained ML model as a runnable service.

Endpoints:
  GET    /deploy/catalog                 supported targets
  GET    /deploy/models?project_id=      trained models that can be packaged
  POST   /deploy/generate                build a bundle (FastAPI service or Streamlit demo)
  GET    /deploy?project_id=             generated bundles
  GET    /deploy/{id}                    one bundle, with its files
  GET    /deploy/{id}/download           the bundle as a .zip
  POST   /deploy/{id}/predict            run the packaged model on some rows ("Try it")
  DELETE /deploy/{id}
"""
from __future__ import annotations

import pickle
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..core.errors import NotFoundError, ValidationError
from ..core.paths import project_dir
from ..database import get_db
from ..models import Dataset, Deployment, MLModel, Project
from ..schemas import (
    DeployableModel,
    DeployGenerateRequest,
    DeploymentDetail,
    DeploymentSummary,
    DeployPredictRequest,
    DeployPredictResponse,
)
from ..services.data_engineering import load_dataframe
from ..services.deployment_studio import TARGETS, catalog, generate_bundle, list_bundle_files

router = APIRouter(prefix="/deploy", tags=["deploy"])

# The headline metric shown for a model, per task (first one present wins).
_PRIMARY_METRICS = {
    "classification": ["accuracy", "f1", "roc_auc"],
    "regression": ["r2", "rmse", "mae"],
    "clustering": ["silhouette", "n_clusters"],
}


def _model_info(row: MLModel) -> dict[str, Any]:
    info = dict(row.metrics_json or {})
    info["task"] = row.task_type
    return info


def _deployable(row: MLModel, db: Session) -> DeployableModel:
    info = _model_info(row)
    metrics = info.get("metrics") or {}
    metric_name = next((m for m in _PRIMARY_METRICS.get(row.task_type, []) if isinstance(metrics.get(m), (int, float))), None)
    ds = db.get(Dataset, row.dataset_id) if row.dataset_id else None
    return DeployableModel(
        id=row.id,
        algorithm=row.algorithm,
        algorithm_label=info.get("algorithm_label") or row.algorithm,
        task=row.task_type,
        target_column=info.get("target_column"),
        dataset_name=ds.name if ds else None,
        n_features=len(info.get("feature_columns") or []),
        primary_metric_name=metric_name,
        primary_metric=float(metrics[metric_name]) if metric_name else None,
        created_at=row.created_at,
    )


def _summary(dep: Deployment) -> DeploymentSummary:
    cfg = dep.config_json or {}
    return DeploymentSummary(
        id=dep.id,
        project_id=dep.project_id,
        target_type=dep.target_type,
        service_name=cfg.get("service_name", ""),
        model_id=cfg.get("model_id"),
        model_label=cfg.get("model_label"),
        created_at=dep.created_at,
        download_url=f"/api/v1/deploy/{dep.id}/download",
    )


def _detail(dep: Deployment) -> DeploymentDetail:
    cfg = dep.config_json or {}
    return DeploymentDetail(
        **_summary(dep).model_dump(),
        slug=cfg.get("slug", ""),
        task=cfg.get("task"),
        files=list_bundle_files(Path(cfg.get("bundle_dir", ""))),
        features=cfg.get("features", []),
        sample_request=cfg.get("sample_request", {}),
        metadata=cfg.get("metadata", {}),
    )


def _get_deployment(deployment_id: str, db: Session) -> Deployment:
    dep = db.get(Deployment, deployment_id)
    if not dep:
        raise NotFoundError("deployment")
    return dep


@router.get("/catalog")
def get_catalog():
    return catalog()


@router.get("/models", response_model=list[DeployableModel])
def list_deployable_models(project_id: str = Query(...), db: Session = Depends(get_db)):
    rows = (
        db.query(MLModel)
        .filter(MLModel.project_id == project_id, MLModel.status == "succeeded")
        .order_by(MLModel.created_at.desc())
        .all()
    )
    return [_deployable(r, db) for r in rows if r.artifact_path and Path(r.artifact_path).is_file()]


@router.post("/generate", response_model=DeploymentDetail, status_code=201)
def generate(payload: DeployGenerateRequest, db: Session = Depends(get_db)):
    if not db.get(Project, payload.project_id):
        raise NotFoundError("project")
    if payload.target_type not in TARGETS:
        raise ValidationError(f"unknown target '{payload.target_type}' (choose one of: {', '.join(TARGETS)})")
    if not payload.model_id:
        raise ValidationError("choose a trained model to package (model_id)")
    row = db.get(MLModel, payload.model_id)
    if not row:
        raise NotFoundError("model")
    if row.project_id != payload.project_id:
        raise ValidationError("that model belongs to a different project")
    if row.status != "succeeded" or not row.artifact_path:
        raise ValidationError("that model hasn't finished training successfully")

    info = _model_info(row)
    ds = db.get(Dataset, row.dataset_id) if row.dataset_id else None
    df = None
    if ds and Path(ds.storage_path).is_file():
        try:
            df = load_dataframe(ds.storage_path)
        except Exception:  # noqa: BLE001 - the dataset only provides examples/types
            df = None

    label = info.get("algorithm_label") or row.algorithm
    default_name = f"{info.get('target_column') or row.task_type} {label}"
    service_name = (payload.service_name or payload.config.get("service_name") or default_name).strip()

    dep = Deployment(project_id=payload.project_id, target_type=payload.target_type,
                     artifact_path="", config_json={}, status="generating")
    db.add(dep)
    db.commit()
    db.refresh(dep)

    out_dir = project_dir(payload.project_id) / "deployments" / dep.id
    try:
        result = generate_bundle(
            out_dir=out_dir,
            target=payload.target_type,
            service_name=service_name,
            model_pickle=Path(row.artifact_path),
            algorithm=row.algorithm,
            model_info=info,
            dataset_name=ds.name if ds else "unknown dataset",
            dataset_df=df,
        )
    except Exception as e:
        # Never leave a half-built package behind, whatever went wrong.
        db.delete(dep)
        db.commit()
        shutil.rmtree(out_dir, ignore_errors=True)
        if isinstance(e, OSError):
            raise ValidationError(f"couldn't write the package files ({e.strerror or e}). "
                                  "If you're on Windows, a shorter STORAGE_ROOT path can help.")
        if isinstance(e, ValueError):
            raise ValidationError(str(e))
        raise

    dep.artifact_path = result["zip_path"]
    dep.status = "generated"
    dep.config_json = {
        "model_id": row.id,
        "model_label": label,
        "task": row.task_type,
        "service_name": result["title"],
        "slug": result["slug"],
        "bundle_dir": result["bundle_dir"],
        "features": result["features"],
        "sample_request": result["sample_request"],
        "metadata": result["metadata"],
    }
    db.commit()
    db.refresh(dep)
    return _detail(dep)


@router.get("", response_model=list[DeploymentSummary])
def list_deployments(project_id: str | None = Query(None), db: Session = Depends(get_db)):
    q = db.query(Deployment).filter(Deployment.status == "generated")
    if project_id:
        q = q.filter(Deployment.project_id == project_id)
    return [_summary(d) for d in q.order_by(Deployment.created_at.desc()).all()]


@router.get("/{deployment_id}", response_model=DeploymentDetail)
def get_deployment(deployment_id: str, db: Session = Depends(get_db)):
    return _detail(_get_deployment(deployment_id, db))


@router.get("/{deployment_id}/download")
def download_deployment(deployment_id: str, db: Session = Depends(get_db)):
    dep = _get_deployment(deployment_id, db)
    zip_path = Path(dep.artifact_path)
    if not zip_path.is_file():
        raise NotFoundError("bundle file")
    return FileResponse(zip_path, media_type="application/zip", filename=zip_path.name)


@router.post("/{deployment_id}/predict", response_model=DeployPredictResponse)
def try_deployment(deployment_id: str, payload: DeployPredictRequest, db: Session = Depends(get_db)):
    """Score rows with the packaged model, the same way the generated service does."""
    dep = _get_deployment(deployment_id, db)
    cfg = dep.config_json or {}
    model_file = Path(cfg.get("bundle_dir", "")) / "model.pkl"
    if not model_file.is_file():
        raise NotFoundError("packaged model")

    features = [f["name"] for f in cfg.get("features", [])]
    unknown = sorted({k for row in payload.instances for k in row} - set(features))
    if unknown:
        raise ValidationError(f"unknown field(s): {', '.join(unknown)}. Expected: {', '.join(features)}")

    # The file was written by this app from its own training run.
    model = pickle.loads(model_file.read_bytes())  # noqa: S301
    frame = pd.DataFrame(payload.instances, columns=features)
    try:
        predictions = pd.Series(model.predict(frame)).tolist()
    except Exception as e:  # noqa: BLE001
        raise ValidationError(f"prediction failed: {e}")

    probabilities = None
    if cfg.get("task") == "classification" and hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(frame)
            labels = [str(x) for x in getattr(model, "classes_", range(proba.shape[1]))]
            probabilities = [dict(zip(labels, map(float, r), strict=True)) for r in proba]
        except Exception:  # noqa: BLE001
            probabilities = None
    return DeployPredictResponse(predictions=predictions, probabilities=probabilities)


@router.delete("/{deployment_id}")
def delete_deployment(deployment_id: str, db: Session = Depends(get_db)):
    dep = _get_deployment(deployment_id, db)
    shutil.rmtree(project_dir(dep.project_id) / "deployments" / dep.id, ignore_errors=True)
    db.delete(dep)
    db.commit()
    return {"message": "deleted", "id": deployment_id}
