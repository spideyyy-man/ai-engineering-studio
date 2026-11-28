"""Deployment Studio: package a trained model and prove the bundle runs on its own."""
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "customer_churn.csv"


def _train(client, project_id, algorithm):
    up = client.post(
        "/api/v1/data/upload",
        data={"project_id": project_id},
        files={"file": ("customer_churn.csv", SAMPLE.read_bytes(), "text/csv")},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]
    # Drop the ID column first, as Data Studio recommends.
    tr = client.post(f"/api/v1/data/datasets/{ds_id}/transform",
                     json={"operation": "drop_column", "params": {"columns": ["customer_id"]}, "inplace": True})
    assert tr.status_code == 200, tr.text
    r = client.post("/api/v1/ml/train", json={
        "project_id": project_id, "dataset_id": ds_id, "target_col": "churned", "algorithm": algorithm,
    })
    assert r.status_code == 200, r.text
    return r.json()["model_id"]


def _generate(client, project_id, model_id, target="fastapi", name="Churn API"):
    return client.post("/api/v1/deploy/generate", json={
        "project_id": project_id, "model_id": model_id, "target_type": target, "service_name": name,
    })


def _extract(client, dep_id, dest: Path) -> Path:
    r = client.get(f"/api/v1/deploy/{dep_id}/download")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        zf.extractall(dest)
    (bundle,) = [p for p in dest.iterdir() if p.is_dir()]
    return bundle


def _run_bundle_tests(bundle: Path) -> subprocess.CompletedProcess:
    """Run the bundle's own smoke test in a fresh process that can't import this app."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_service.py"],
        cwd=bundle, env=env, capture_output=True, text=True, timeout=300,
    )


@pytest.fixture()
def logreg_model(client, project_id):
    return _train(client, project_id, "logistic_regression")


def test_lists_trained_models(client, project_id, logreg_model):
    r = client.get("/api/v1/deploy/models", params={"project_id": project_id})
    assert r.status_code == 200
    (m,) = r.json()
    assert m["id"] == logreg_model
    assert m["task"] == "classification"
    assert m["target_column"] == "churned"
    assert m["n_features"] == 7
    assert m["primary_metric_name"] == "accuracy"


def test_fastapi_bundle_contents(client, project_id, logreg_model):
    r = _generate(client, project_id, logreg_model)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["slug"] == "churn-api"
    files = {f["path"]: f for f in body["files"]}
    assert {"main.py", "estimators.py", "model.pkl", "requirements.txt", "Dockerfile",
            "README.md", "sample_request.json", "test_service.py"} <= set(files)
    assert files["model.pkl"]["content"] is None  # binary, never inlined
    reqs = files["requirements.txt"]["content"]
    assert "scikit-learn==" in reqs and "fastapi==" in reqs and "xgboost" not in reqs
    assert 'CMD ["uvicorn", "main:app"' in files["Dockerfile"]["content"]
    sample = body["sample_request"]["instances"][0]
    assert "customer_id" not in sample and "churned" not in sample
    assert set(sample) == {f["name"] for f in body["features"]}


def test_fastapi_bundle_runs_standalone(client, project_id, logreg_model, tmp_path):
    dep = _generate(client, project_id, logreg_model).json()
    bundle = _extract(client, dep["id"], tmp_path)
    result = _run_bundle_tests(bundle)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout


def test_xgboost_bundle_runs_without_the_studio(client, project_id, tmp_path):
    """XGBoost classifiers are wrapped in a Studio class inside the pickle; the
    bundle's estimators.py must stand in for it."""
    model_id = _train(client, project_id, "xgboost_clf")
    dep = _generate(client, project_id, model_id, name="xgb churn").json()
    reqs = {f["path"]: f for f in dep["files"]}["requirements.txt"]["content"]
    assert "xgboost==" in reqs
    bundle = _extract(client, dep["id"], tmp_path)
    result = _run_bundle_tests(bundle)
    assert result.returncode == 0, result.stdout + result.stderr


def test_streamlit_bundle(client, project_id, logreg_model):
    r = _generate(client, project_id, logreg_model, target="streamlit", name="Churn demo")
    assert r.status_code == 201, r.text
    files = {f["path"]: f for f in r.json()["files"]}
    assert "streamlit_app.py" in files and "main.py" not in files
    assert "streamlit==" in files["requirements.txt"]["content"]
    assert "8501" in files["Dockerfile"]["content"]
    compile(files["streamlit_app.py"]["content"], "streamlit_app.py", "exec")  # valid Python


def test_try_it_predicts_with_the_packaged_model(client, project_id, logreg_model):
    dep = _generate(client, project_id, logreg_model).json()
    r = client.post(f"/api/v1/deploy/{dep['id']}/predict", json=dep["sample_request"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["predictions"][0] in ("yes", "no")
    assert set(body["probabilities"][0]) == {"yes", "no"}
    assert abs(sum(body["probabilities"][0].values()) - 1) < 1e-6

    # Missing fields are fine (imputed); unknown ones are rejected.
    assert client.post(f"/api/v1/deploy/{dep['id']}/predict", json={"instances": [{}]}).status_code == 200
    bad = client.post(f"/api/v1/deploy/{dep['id']}/predict", json={"instances": [{"customer_id": "C1"}]})
    assert bad.status_code == 422
    assert "customer_id" in bad.json()["message"]


def test_list_and_delete(client, project_id, logreg_model):
    dep = _generate(client, project_id, logreg_model).json()
    listed = client.get("/api/v1/deploy", params={"project_id": project_id}).json()
    assert [d["id"] for d in listed] == [dep["id"]]

    assert client.delete(f"/api/v1/deploy/{dep['id']}").status_code == 200
    assert client.get(f"/api/v1/deploy/{dep['id']}").status_code == 404
    assert client.get("/api/v1/deploy", params={"project_id": project_id}).json() == []


def test_generate_validation(client, project_id, logreg_model):
    assert _generate(client, project_id, logreg_model, target="kubernetes").status_code == 422
    assert _generate(client, project_id, "no-such-model").status_code == 404
    other = client.post("/api/v1/projects", json={"name": "other"}).json()["id"]
    r = _generate(client, other, logreg_model)
    assert r.status_code == 422
    assert "different project" in r.json()["message"]


def test_feature_names_become_valid_python():
    import pandas as pd

    from app.services.deployment_studio.bundle import build_feature_schema

    df = pd.DataFrame({"2nd col": [1.0], "class": ["a"], "model_x": [True], "a-b": ["x"], "a b": ["y"]})
    schema = build_feature_schema(list(df.columns), df)
    names = [f["py_name"] for f in schema]
    assert all(n.isidentifier() for n in names)
    assert len(set(names)) == len(names)
    assert "class" not in names and not any(n.startswith("model_") for n in names)
    assert [f["py_type"] for f in schema] == ["float", "str", "bool", "str", "str"]


def test_failed_generation_leaves_nothing_behind(client, project_id, logreg_model, monkeypatch):
    from app.routers import deployment as dep_router

    def boom(**kwargs):
        raise OSError(36, "File name too long")

    monkeypatch.setattr(dep_router, "generate_bundle", boom)
    r = _generate(client, project_id, logreg_model)
    assert r.status_code == 422
    assert "couldn't write the package files" in r.json()["message"]
    assert client.get("/api/v1/deploy", params={"project_id": project_id}).json() == []
