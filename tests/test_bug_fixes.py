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


def test_fmt_tavily_parses_dict_and_list_formats():
    dict_payload = {
        "query": "react usememo",
        "results": [
            {"url": "https://react.dev/reference/react/useMemo", "content": "Cache calculations."}
        ],
    }
    formatted = main._fmt_tavily(dict_payload)
    assert formatted == "[Web] https://react.dev/reference/react/useMemo\nCache calculations."

    assert main._fmt_tavily({"error": "timeout"}) == "Search error: timeout"
    assert main._fmt_tavily({"query": "x", "results": []}) == "No search results found."

    list_payload = [{"url": "https://fastapi.tiangolo.com", "content": "FastAPI guide"}]
    assert main._fmt_tavily(list_payload) == "[Web] https://fastapi.tiangolo.com\nFastAPI guide"


def test_final_answer_preserves_deep_context_when_kb_and_web_are_full(monkeypatch):
    captured = {}

    def _capture_llm():
        def _invoke(prompt_value):
            captured["prompt"] = prompt_value.to_string()
            return "Synthesized answer"

        return RunnableLambda(_invoke)

    monkeypatch.setattr(main, "power_llm", _capture_llm)

    state = {
        "question": "How to optimize React rendering with FastAPI streaming?",
        "kb_context": "KB_FILLER " * 350,
        "web_context": "WEB_FILLER " * 318,
        "deep_context": "DEEP_RESEARCH_UNIQUE_TOKEN: React memoization + FastAPI StreamingResponse",
    }

    res = main.final_answer_node(state)
    assert res["source"] == "deep_research"
    assert res["answer"] == "Synthesized answer"
    assert "DEEP_RESEARCH_UNIQUE_TOKEN" in captured["prompt"]
    assert "KB_FILLER" in captured["prompt"]
    assert "WEB_FILLER" in captured["prompt"]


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
