"""Regression tests for #105: Studio optimization output_dir confinement and secret sanitization."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from prunequest.studio.security.middleware import sanitize_sensitive_data
from prunequest.studio.server import create_app


def test_sanitize_sensitive_data_preserves_benign_keys_and_masks_secrets():
    payload = {
        "max_new_tokens": 512,
        "tokens_per_sec": 42.5,
        "cache_key": "abc123",
        "hf_token": "hf_secretValue1234567890",
        "api_key": "my_api_key",
        "error": "Auth failed with token hf_abcdefghijklmnopqrstuvwxyz",
    }
    cleaned = sanitize_sensitive_data(payload)
    assert cleaned["max_new_tokens"] == 512
    assert cleaned["tokens_per_sec"] == 42.5
    assert cleaned["cache_key"] == "abc123"
    assert cleaned["hf_token"] == "[REDACTED]"
    assert cleaned["api_key"] == "[REDACTED]"
    assert "hf_abcdefghijklmnopqrstuvwxyz" not in cleaned["error"]
    assert "[REDACTED]" in cleaned["error"]


def test_optimization_start_and_preflight_reject_escaping_output_dir(tmp_path):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    outside = tmp_path / "outside"
    mock_mgr = MagicMock()
    mock_mgr.runs_root = str(runs_root)

    with patch("prunequest.studio.api.routes_optimization.JobManager", return_value=mock_mgr):
        client = TestClient(create_app())
        for endpoint in ("/api/v1/optimization/start", "/api/v1/optimization/preflight"):
            for bad_out in (str(outside), str(runs_root / ".." / "escape")):
                res = client.post(
                    endpoint,
                    json={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "output_dir": bad_out},
                )
                assert res.status_code == 400, f"{endpoint} accepted {bad_out}: {res.text}"
                assert "escapes authorized base" in res.json()["detail"]

    mock_mgr.start_job.assert_not_called()


def test_optimization_active_sanitizes_progress_and_error(tmp_path):
    mock_job = SimpleNamespace(
        job_id="job_1",
        run_id="run_1",
        status="running",
        request_params={"model_id": "org/m", "benchmark": "gsm8k", "retain": 0.99},
        created_at="2026-12-25T00:00:00Z",
        started_at="2026-12-25T00:00:01Z",
        progress={"tokens_per_sec": 12.3, "hf_token": "hf_secret123456789012345"},
        error="Failed using hf_1234567890abcdefghijklmnop",
    )
    mock_mgr = MagicMock()
    mock_mgr.get_active_job.return_value = mock_job

    with patch("prunequest.studio.api.routes_optimization.JobManager", return_value=mock_mgr):
        res = TestClient(create_app()).get("/api/v1/optimization/active")

    assert res.status_code == 200
    job = res.json()["job"]
    assert job["progress"]["tokens_per_sec"] == 12.3
    assert job["progress"]["hf_token"] == "[REDACTED]"
    assert "hf_1234567890abcdefghijklmnop" not in job["error"]
    assert "[REDACTED]" in job["error"]
