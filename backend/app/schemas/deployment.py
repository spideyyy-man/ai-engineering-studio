from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DeployGenerateRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    project_id: str
    target_type: str   # fastapi | streamlit
    model_id: str | None = None
    service_name: str | None = None
    rag_index_id: str | None = None   # reserved: RAG deployments aren't supported yet
    agent_id: str | None = None       # reserved: agent deployments aren't supported yet
    config: dict[str, Any] = {}


class DeploymentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    target_type: str
    artifact_path: str
    status: str
    created_at: datetime


class DeployableModel(BaseModel):
    """A trained ML model that can be packaged."""
    id: str
    algorithm: str
    algorithm_label: str
    task: str
    target_column: str | None = None
    dataset_name: str | None = None
    n_features: int
    primary_metric_name: str | None = None
    primary_metric: float | None = None
    created_at: datetime


class BundleFile(BaseModel):
    path: str
    size_bytes: int
    content: str | None = None   # None for binary or very large files (model.pkl)


class DeploymentSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str
    project_id: str
    target_type: str
    service_name: str
    model_id: str | None = None
    model_label: str | None = None
    created_at: datetime
    download_url: str


class DeploymentDetail(DeploymentSummary):
    model_config = ConfigDict(protected_namespaces=())

    slug: str
    task: str | None = None
    files: list[BundleFile]
    features: list[dict[str, Any]]
    sample_request: dict[str, Any]
    metadata: dict[str, Any]


class DeployPredictRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class DeployPredictResponse(BaseModel):
    predictions: list[Any]
    probabilities: list[dict[str, float]] | None = None
