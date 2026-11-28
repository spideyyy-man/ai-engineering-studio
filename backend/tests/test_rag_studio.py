"""RAG studio: build an index, query it, and the source-safety rules."""
import pytest

DOC = (
    "Gradient boosting builds an ensemble of shallow trees, each one correcting the last. "
    "Random forests average many deep trees trained on bootstrap samples. "
    "Logistic regression is a linear model for classification that outputs probabilities. "
    "K-means clustering groups points around a fixed number of centroids."
)


def _ingest(client, project_id, kind, location):
    return client.post(
        "/api/v1/rag/ingest",
        json={"project_id": project_id, "name": "idx", "sources": [{"kind": kind, "location": location}],
              "chunking_strategy": "sentence", "chunk_size": 32, "chunk_overlap": 0},
    )


def test_ingest_and_query_text(client, project_id):
    r = _ingest(client, project_id, "text", DOC)
    assert r.status_code == 200, r.text
    index_id = r.json()["index"]["id"]
    assert r.json()["n_chunks"] >= 1

    for retriever in ("dense", "sparse", "hybrid", "mmr"):
        q = client.post(
            "/api/v1/rag/query",
            json={"index_id": index_id, "question": "what averages bootstrap trees?",
                  "retriever_type": retriever, "k": 3, "generate_answer": False},
        )
        assert q.status_code == 200, f"{retriever}: {q.text}"
        assert q.json()["docs"], retriever


def test_file_inside_allowed_dir_is_read(client, project_id, paths):
    f = paths["allowed"] / "notes.md"
    f.write_text(DOC, encoding="utf-8")
    assert _ingest(client, project_id, "file", str(f)).status_code == 200


def test_file_inside_storage_is_read(client, project_id, paths):
    f = paths["storage"] / "inside.txt"
    f.write_text(DOC, encoding="utf-8")
    assert _ingest(client, project_id, "txt", "inside.txt").status_code == 200


@pytest.mark.parametrize("name", ["secret.txt", "../outside/secret.txt"])
def test_file_outside_allowed_dirs_is_refused(client, project_id, paths, name):
    (paths["outside"] / "secret.txt").write_text("do not read", encoding="utf-8")
    target = paths["outside"] / "secret.txt" if name == "secret.txt" else paths["allowed"] / name
    r = _ingest(client, project_id, "file", str(target))
    assert r.status_code == 422
    assert "outside the folders" in r.json()["message"]


def test_non_text_file_is_refused(client, project_id, paths):
    key = paths["allowed"] / "id_rsa"
    key.write_text("-----BEGIN KEY-----", encoding="utf-8")
    r = _ingest(client, project_id, "file", str(key))
    assert r.status_code == 422


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/healthz",
    "http://169.254.169.254/latest/meta-data",
    "http://10.1.2.3/",
    "http://[::1]/",
    "file:///etc/passwd",
])
def test_private_and_non_http_urls_are_refused(client, project_id, url):
    r = _ingest(client, project_id, "url", url)
    assert r.status_code == 422


# ───────────────────────── real vector store (FAISS) and dense embedders ─────
import os  # noqa: E402
from pathlib import Path  # noqa: E402

GLOSSARY = Path(__file__).resolve().parents[2] / "samples" / "ml_glossary.md"


def _build(client, project_id, embedder, provider, store="faiss", ann="hnsw"):
    r = client.post("/api/v1/rag/ingest", json={
        "project_id": project_id, "name": f"{embedder}-{store}-{ann}",
        "sources": [{"kind": "text", "location": GLOSSARY.read_text(encoding="utf-8")}],
        "chunking_strategy": "recursive", "chunk_size": 64, "chunk_overlap": 8,
        "embedding_provider": provider, "embedding_model": embedder,
        "vector_store": store, "ann_index": ann,
    })
    assert r.status_code == 200, r.text
    return r.json()


def _store_dir(paths, project_id, body) -> Path:
    return paths["storage"] / "projects" / project_id / "vectorstores" / body["index"]["id"]


def _top_chunk(client, index_id, question, retriever="dense"):
    r = client.post("/api/v1/rag/query", json={
        "index_id": index_id, "question": question, "retriever_type": retriever,
        "k": 3, "generate_answer": False,
    })
    assert r.status_code == 200, r.text
    return r.json()["docs"][0]["content"]


@pytest.mark.parametrize("ann", ["flat", "hnsw"])
def test_lsa_vectors_are_indexed_in_faiss(client, project_id, paths, ann):
    body = _build(client, project_id, "lsa", "lsa", "faiss", ann)
    assert body["embed_kind"] == "lsa"
    assert body["vector_store"] == "faiss"
    assert body["ann_index"] == ann
    assert body["index"]["vector_store"] == "faiss"
    store = _store_dir(paths, project_id, body)
    assert (store / "faiss.index").is_file() and (store / "lsa.joblib").is_file()

    for retriever in ("dense", "hybrid", "mmr"):
        top = _top_chunk(client, body["index"]["id"], "duplicate rows leak between train and test", retriever)
        assert "duplicate" in top.lower(), (retriever, top)


def test_lsa_in_memory_store(client, project_id, paths):
    body = _build(client, project_id, "lsa", "lsa", "numpy", "flat")
    assert body["vector_store"] == "numpy"
    assert not (_store_dir(paths, project_id, body) / "faiss.index").exists()
    assert "duplicate" in _top_chunk(client, body["index"]["id"], "identical duplicate records").lower()


def test_tfidf_explains_why_it_stays_out_of_faiss(client, project_id):
    body = _build(client, project_id, "tfidf", "tfidf", "faiss", "hnsw")
    assert body["vector_store"] == "numpy"
    assert any("sparse" in n for n in body["notes"])


def test_unavailable_embedder_falls_back_with_a_note(client, project_id):
    body = _build(client, project_id, "colbert-v2", "ragatouille")
    assert body["embed_kind"] == "tfidf"
    assert any("isn't available" in n for n in body["notes"])


def test_catalog_marks_what_actually_runs(client):
    cat = client.get("/api/v1/rag/catalog").json()
    available = {e["key"] for e in cat["embeddings"] if e.get("available")}
    assert {"lsa", "BAAI/bge-small-en-v1.5", "nomic-embed-text"} <= available
    assert {s["key"] for s in cat["vector_stores"] if s.get("available")} == {"faiss", "numpy"}


@pytest.mark.skipif(os.environ.get("RUN_FASTEMBED") != "1",
                    reason="downloads a ~70 MB model; set RUN_FASTEMBED=1 to run")
def test_fastembed_neural_embeddings(client, project_id):
    pytest.importorskip("fastembed")
    body = _build(client, project_id, "BAAI/bge-small-en-v1.5", "fastembed", "faiss", "hnsw")
    assert body["embed_kind"] == "neural", body["notes"]
    assert body["dim"] == 384 and body["vector_store"] == "faiss"
    # Semantic match with no shared keywords: "repeated records" -> duplicate rows.
    assert "duplicate" in _top_chunk(client, body["index"]["id"], "repeated records in my table").lower()
