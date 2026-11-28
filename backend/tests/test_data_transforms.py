"""Data Studio endpoints that change data: transforms, history/undo, auto-fix, clean."""
from pathlib import Path

import pytest

SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "customer_churn.csv"
BASE = "/api/v1/data/datasets"


@pytest.fixture()
def churn_id(client, project_id):
    """A fresh copy of the sample churn data: 603 rows x 9 columns, with 3
    duplicate rows, missing values and an outlier."""
    r = client.post(
        "/api/v1/data/upload",
        data={"project_id": project_id},
        files={"file": ("customer_churn.csv", SAMPLE.read_bytes(), "text/csv")},
    )
    assert r.status_code == 201, r.text
    assert (r.json()["n_rows"], r.json()["n_cols"]) == (603, 9)
    return r.json()["id"]


def _transform(client, ds_id, operation, params=None, inplace=True):
    return client.post(
        f"{BASE}/{ds_id}/transform",
        json={"operation": operation, "params": params or {}, "inplace": inplace},
    )


def _shape(client, ds_id):
    body = client.get(f"{BASE}/{ds_id}").json()
    return body["n_rows"], body["n_cols"]


def test_inplace_transform_records_history_and_undo_restores(client, churn_id):
    r = _transform(client, churn_id, "drop_column", {"columns": ["customer_id"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["n_cols_before"], body["n_cols_after"]) == (9, 8)
    assert body["history_step"] is not None
    assert _shape(client, churn_id) == (603, 8)

    history = client.get(f"{BASE}/{churn_id}/history").json()["entries"]
    assert len(history) == 1
    assert history[0]["operation"] == "drop_column"

    undo = client.post(f"{BASE}/{churn_id}/undo")
    assert undo.status_code == 200, undo.text
    assert undo.json()["n_cols_after"] == 9
    assert undo.json()["history_remaining"] == 0
    assert _shape(client, churn_id) == (603, 9)
    assert client.get(f"{BASE}/{churn_id}/history").json()["entries"] == []


def test_undo_twice_steps_back_through_history(client, churn_id):
    assert _transform(client, churn_id, "drop_duplicates").status_code == 200
    assert _transform(client, churn_id, "drop_column", {"columns": ["customer_id"]}).status_code == 200
    assert _shape(client, churn_id) == (600, 8)

    assert client.post(f"{BASE}/{churn_id}/undo").json()["operation"] == "drop_column"
    assert _shape(client, churn_id) == (600, 9)
    assert client.post(f"{BASE}/{churn_id}/undo").json()["operation"] == "drop_duplicates"
    assert _shape(client, churn_id) == (603, 9)


def test_undo_with_no_history_is_refused(client, churn_id):
    r = client.post(f"{BASE}/{churn_id}/undo")
    assert r.status_code == 422
    assert "nothing to undo" in r.json()["message"]


def test_drop_duplicates_removes_the_three_copies(client, churn_id):
    r = _transform(client, churn_id, "drop_duplicates")
    assert r.status_code == 200, r.text
    assert (r.json()["n_rows_before"], r.json()["n_rows_after"]) == (603, 600)


def test_not_inplace_creates_a_new_dataset_and_keeps_the_original(client, churn_id):
    r = _transform(client, churn_id, "drop_duplicates", inplace=False)
    assert r.status_code == 200, r.text
    new = r.json()["new_dataset"]
    assert new is not None and new["id"] != churn_id
    assert new["n_rows"] == 600
    assert _shape(client, churn_id) == (603, 9)
    # The original keeps no history: nothing was changed in place.
    assert client.get(f"{BASE}/{churn_id}/history").json()["entries"] == []


def test_fill_median_removes_missing_values(client, churn_id):
    r = _transform(client, churn_id, "fill_median", {"columns": ["total_charges"]})
    assert r.status_code == 200, r.text
    after = r.json()["stats_diff"]["total_charges"]["after"]
    assert after["missing"] == 0


def test_unknown_operation_is_rejected(client, churn_id):
    r = _transform(client, churn_id, "make_it_better")
    assert r.status_code == 422


def test_auto_fix_applies_recommended_fixes_to_a_copy(client, churn_id):
    r = client.post(f"{BASE}/{churn_id}/auto-fix", json={"inplace": False}, params={"target_col": "churned"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_applied"] >= 1
    assert body["n_failed"] == 0
    assert body["new_dataset"] is not None
    assert {s["status"] for s in body["steps"]} <= {"applied", "skipped", "failed"}
    assert _shape(client, churn_id) == (603, 9)


def test_clean_dataset_converges_into_a_new_dataset(client, churn_id):
    r = client.post(f"{BASE}/{churn_id}/clean-dataset", json={"target_col": "churned", "max_rounds": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 1 <= body["rounds_run"] <= 5
    assert isinstance(body["final_issues_count"], int)
    assert body["new_dataset"] is not None
    assert body["new_dataset"]["n_rows"] <= 603
    assert _shape(client, churn_id) == (603, 9)
