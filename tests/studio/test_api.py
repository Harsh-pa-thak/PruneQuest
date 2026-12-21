"""
Tests for PruneQuest Studio API endpoints.
"""

from fastapi.testclient import TestClient
from prunequest.studio.server import create_app
from transformers import LlamaConfig
import tempfile
import os
import json


def test_health_and_system():
    app = create_app()
    client = TestClient(app)

    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "version" in data

    sys_res = client.get("/api/v1/system")
    assert sys_res.status_code == 200
    sys_data = sys_res.json()
    assert "os_name" in sys_data
    assert "python_version" in sys_data
    assert "torch_version" in sys_data
    assert "cuda_available" in sys_data
    assert "ram_total_gb" in sys_data


def test_models_inspect_and_popular():
    app = create_app()
    client = TestClient(app)

    pop_res = client.get("/api/v1/models/popular")
    assert pop_res.status_code == 200
    popular = pop_res.json()
    assert len(popular) > 0
    assert any("Qwen" in m["name"] for m in popular)

    # Inspect supported architecture
    insp_res = client.post("/api/v1/models/inspect", json={"model_id": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert insp_res.status_code == 200
    insp_data = insp_res.json()
    assert insp_data["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert insp_data["supported"] is True
    assert insp_data["architecture"] == "qwen2"
    assert insp_data["tier"] in ("LEVEL_2_EXPERIMENTAL_PRUNING", "LEVEL_3_VERIFIED_PRUNING")


def test_benchmarks_and_dataset_endpoints():
    app = create_app()
    client = TestClient(app)

    bench_res = client.get("/api/v1/benchmarks")
    assert bench_res.status_code == 200
    benchmarks = bench_res.json()
    assert len(benchmarks) >= 2
    assert any(b["name"] == "gsm8k" for b in benchmarks)

    # Test custom dataset inspect, preview, and validate
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = os.path.join(tmpdir, "qa.jsonl")
        records = [
            {"question": "What is 2+2?", "answer": "4"},
            {"question": "What is 3*5?", "answer": "15"},
            {"question": "What is 10/2?", "answer": "5"},
            {"question": "What is 7-4?", "answer": "3"},
        ]
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        # Inspect
        insp_res = client.post("/api/v1/datasets/inspect", json={"source": jsonl_path})
        assert insp_res.status_code == 200
        insp_data = insp_res.json()
        assert insp_data["schema_info"]["num_records"] == 4
        assert insp_data["field_mapping"]["input_column"] == "question"
        assert insp_data["field_mapping"]["target_column"] == "answer"

        # Preview
        prev_res = client.post("/api/v1/datasets/preview", json={"source": jsonl_path, "limit": 2})
        assert prev_res.status_code == 200
        prev_data = prev_res.json()
        assert len(prev_data["samples"]) == 2

        # Validate: 4 rows cannot satisfy default partitions (128+64+512=704).
        # Silent partition-size clamping was removed (issue #106), so this is
        # correctly rejected rather than a false positive.
        val_res = client.post("/api/v1/datasets/validate", json={"source": jsonl_path})
        assert val_res.status_code == 200
        val_data = val_res.json()
        assert val_data["valid"] is False


def test_optimization_preflight():
    app = create_app()
    client = TestClient(app)

    req = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "benchmark": "gsm8k",
        "retain": 0.99,
        "preset": "quick",
        "strategy": "auto",
        "device": "auto",
    }
    res = client.post("/api/v1/optimization/preflight", json=req)
    assert res.status_code == 200
    data = res.json()
    assert data["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert data["strategy"] in ("joint", "flap", "block")
    assert data["target_retention"] == 0.99
    assert data["disk_sufficient"] is True


def test_preflight_weight_estimate_includes_embeddings_and_output_head(tmp_path):
    config = LlamaConfig(
        vocab_size=65_536,
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    config.save_pretrained(tmp_path)

    response = TestClient(create_app()).post(
        "/api/v1/optimization/preflight",
        json={"model_id": str(tmp_path), "device": "cpu"},
    )

    assert response.status_code == 200, response.text
    hidden = config.hidden_size
    kv_width = hidden // config.num_attention_heads * config.num_key_value_heads
    attention = 2 * hidden * (hidden + kv_width)
    mlp = 3 * hidden * config.intermediate_size
    layer_norms = 2 * hidden
    embeddings_and_head = 2 * hidden * config.vocab_size
    parameters = embeddings_and_head + config.num_hidden_layers * (attention + mlp + layer_norms) + hidden
    data = response.json()
    assert data["architecture"] == "llama"
    assert data["weights_gb"] == round(parameters * 2 / 1024**3, 2)
    assert data["estimated_peak_memory_gb"] >= data["weights_gb"]


def test_preflight_reports_effective_search_limits(tmp_path):
    LlamaConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=80,
    ).save_pretrained(tmp_path)

    with TestClient(create_app()) as client:
        for strategy, overrides, expected in [
            ("joint", {}, (2, 1)),
            ("joint", {"max_iterations": 7, "batch_size": 3}, (7, 3)),
            ("flap", {"max_iterations": 7, "batch_size": 3}, (4, 3)),
            ("block", {"max_iterations": 7, "batch_size": 3}, (7, 1)),
        ]:
            response = client.post("/api/v1/optimization/preflight", json={
                "model_id": str(tmp_path),
                "strategy": strategy,
                "preset": "quick",
                "device": "cpu",
                **overrides,
            })
            assert response.status_code == 200, response.text
            body = response.json()
            assert (body["max_iterations"], body["batch_size"]) == expected


def test_model_inspection_loads_the_requested_revision(monkeypatch):
    requested = []

    def load_config(model_id, *, revision, trust_remote_code):
        requested.append((model_id, revision, trust_remote_code))
        return LlamaConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4)

    monkeypatch.setattr("prunequest.models.discovery.AutoConfig.from_pretrained", load_config)
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/v1/models/inspect", json={"model_id": "test/model", "revision": "abc1234"}
        )

    assert response.status_code == 200
    assert requested == [("test/model", "abc1234", False)]
    assert response.json()["revision"] == "abc1234"
    assert response.json()["architecture"] == "llama"


def test_strategy_support_lists_families_by_pruning_method():
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/models/strategy-support")

    assert response.status_code == 200
    support = {strategy: set(families) for strategy, families in response.json().items()}
    assert {"llama", "qwen2", "mistral"} <= support["joint"]
    assert {"gemma", "phi3"} <= support["block"] - support["flap"]
    assert support["joint"] == support["flap"] & support["block"]
    assert support["auto"] == support["flap"] | support["block"]


def test_unknown_api_and_docs_subpaths_return_404():
    with TestClient(create_app()) as client:
        for path in ("/api", "/api/v1/does-not-exist", "/docs/missing", "/openapi.json/missing"):
            response = client.get(path)
            assert response.status_code == 404, f"Expected 404 for {path}, got {response.status_code}"

        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_inspect_model_matches_preflight_parameter_and_weight_estimates(tmp_path):
    config = LlamaConfig(
        vocab_size=65_536,
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    config.save_pretrained(tmp_path)

    with TestClient(create_app()) as client:
        insp_res = client.post("/api/v1/models/inspect", json={"model_id": str(tmp_path)})
        pref_res = client.post(
            "/api/v1/optimization/preflight",
            json={"model_id": str(tmp_path), "device": "cpu"},
        )

    assert insp_res.status_code == 200
    assert pref_res.status_code == 200
    insp = insp_res.json()
    pref = pref_res.json()
    hidden = config.hidden_size
    kv_width = hidden // config.num_attention_heads * config.num_key_value_heads
    expected_params = (
        2 * hidden * config.vocab_size
        + config.num_hidden_layers * (2 * hidden * (hidden + kv_width) + 3 * hidden * config.intermediate_size + 2 * hidden)
        + hidden
    )
    assert insp["estimated_params"] == expected_params
    assert insp["estimated_weights_gb"] == pref["weights_gb"] == round(expected_params * 2 / 1024**3, 2)
