"""Phase 1 regression tests for verified pipeline and deployment bug fixes."""

from pathlib import Path

from langchain_core.runnables import RunnableLambda

import main

ROOT_DIR = Path(__file__).resolve().parent.parent


def _failing_llm():
    def _raise(_):
        raise RuntimeError("Simulated LLM outage")

    return RunnableLambda(_raise)


def test_guardrail_fallback_allows_javascript_and_trust_in_react(monkeypatch):
    monkeypatch.setattr(main, "fast_llm", _failing_llm)

    js_result = main.guardrail_node({"question": "How do closures work in JavaScript?"})
    assert js_result == {"is_relevant": True}

    trust_result = main.guardrail_node({"question": "Why should I trust React hooks?"})
    assert trust_result == {"is_relevant": True}


def test_guardrail_fallback_blocks_unsupported_languages(monkeypatch):
    monkeypatch.setattr(main, "fast_llm", _failing_llm)

    for query in [
        "How do I write a class in Java?",
        "Explain ownership in Rust",
        "How do pointers work in C++?",
    ]:
        res = main.guardrail_node({"question": query})
        assert res["is_relevant"] is False
        assert res["source"] == "guardrail"


def test_dockerignore_excludes_secrets_and_local_stores():
    dockerignore = (ROOT_DIR / ".dockerignore").read_text(encoding="utf-8").splitlines()
    entries = {line.strip() for line in dockerignore if line.strip() and not line.strip().startswith("#")}

    for required in [".env", ".env.yaml", "qdrant_db/", "knowledge_base/raw_docs/", ".git/", "tests/"]:
        assert required in entries


def test_docker_compose_port_matches_healthcheck():
    compose_text = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "PORT=8000" in compose_text
    assert '"8000:8000"' in compose_text
    assert "http://localhost:8000/api/status" in compose_text
