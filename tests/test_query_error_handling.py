import sys
import types

from fastapi.testclient import TestClient

from app import main
from app.diagnostics import get_upstream_status_code, log_backend_failure
from app.services.retrieval import embeddings


class UpstreamFailure(Exception):
    status_code = 401


def test_backend_error_returns_bad_gateway_without_exception_message(monkeypatch):
    class FailedAgent:
        def invoke(self, *_args, **_kwargs):
            raise UpstreamFailure("authorization header must not be returned")

    monkeypatch.setattr(main, "rag_agent", FailedAgent())
    monkeypatch.setattr(main, "guard", lambda _message: (False, None))
    response = TestClient(main.app).post("/query", json={"q": "synthetic test"})

    assert response.status_code == 502
    assert response.json()["status"] == "error"
    assert "authorization header" not in response.text


def test_unexpected_backend_error_returns_internal_server_error(monkeypatch):
    class FailedAgent:
        def invoke(self, *_args, **_kwargs):
            raise RuntimeError("internal detail")

    monkeypatch.setattr(main, "rag_agent", FailedAgent())
    monkeypatch.setattr(main, "guard", lambda _message: (False, None))
    response = TestClient(main.app).post("/query", json={"q": "synthetic test"})

    assert response.status_code == 500
    assert "internal detail" not in response.text


def test_safe_backend_diagnostic_logs_type_and_status_only(monkeypatch):
    logged = {}

    def capture_log(_message, **attributes):
        logged.update(attributes)

    monkeypatch.setattr("app.diagnostics.logfire.error", capture_log)
    error = UpstreamFailure("secret credential value")

    assert log_backend_failure("planner", error) == 401
    assert logged == {
        "stage": "planner",
        "exception_type": "UpstreamFailure",
        "upstream_status_code": 401,
    }
    assert "secret credential value" not in repr(logged)


def test_backend_diagnostic_extracts_wrapped_provider_status_safely():
    class ProviderFailure(Exception):
        code = 429

    try:
        try:
            raise ProviderFailure("provider details must not be logged")
        except ProviderFailure as cause:
            raise RuntimeError("wrapped provider failure") from cause
    except RuntimeError as error:
        assert get_upstream_status_code(error) == 429


def test_embedding_fallback_uses_sentence_transformer(monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self, _model_name):
            pass

    fake_module = types.ModuleType("sentence_transformers")
    setattr(fake_module, "SentenceTransformer", FakeSentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(embeddings, "_probe_gemini", lambda: None)
    monkeypatch.setattr(embeddings, "_active_model", None)
    monkeypatch.setattr(embeddings, "_model_type", None)

    embeddings._init()

    assert embeddings._model_type == "fallback"
    assert isinstance(embeddings._active_model, FakeSentenceTransformer)
