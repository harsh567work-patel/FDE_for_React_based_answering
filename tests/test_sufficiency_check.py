"""Unit tests for SUFFICIENCY_CHECK pipeline gating, quote verification, and refusals."""

import json
import time

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import main


def _make_kb_docs():
    return [
        (
            Document(
                page_content="## Depends\n\nDepends declares shared FastAPI dependencies so endpoints reuse database sessions and auth logic cleanly.",
                metadata={
                    "technology": "FastAPI",
                    "version": "0.168.5",
                    "url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
                    "section": "Depends",
                    "tier": 1,
                },
            ),
            0.85,
        ),
        (
            Document(
                page_content="## BackgroundTasks\n\nBackgroundTasks runs non-blocking work after returning an HTTP response in FastAPI.",
                metadata={
                    "technology": "FastAPI",
                    "version": "0.168.5",
                    "url": "https://fastapi.tiangolo.com/tutorial/background-tasks/",
                    "section": "BackgroundTasks",
                    "tier": 1,
                },
            ),
            0.83,
        ),
    ]


class _FakeVS:
    def __init__(self, docs):
        self.docs = docs

    def similarity_search_with_score(self, q, k=16):
        return self.docs


def test_parse_nested_json_and_whitespace_quote_verifier():
    nested = 'Here is the result:\n```json\n{"parts": [{"part": "What is useMemo?", "chunk": 1, "quote": "cache the   result\nof a calculation"}]}\n```'
    parsed = main._parse_nested_json(nested)
    assert isinstance(parsed, dict)
    assert len(parsed["parts"]) == 1

    chunks = {
        1: {
            "url": "https://react.dev/reference/react/useMemo",
            "body": "useMemo is a React Hook that lets you cache the result of a calculation between re-renders.",
        }
    }
    assert main._verify_quote_in_chunk("cache the   result\nof a calculation", 1, chunks) is True
    assert main._verify_quote_in_chunk("completely fabricated sentence", 1, chunks) is False
    assert main._verify_quote_in_chunk("cache the result", 99, chunks) is False
    assert main._verify_quote_in_chunk(None, 1, chunks) is False

    assert main._parse_nested_json("not json at all") is None


def test_sufficiency_all_supported_skips_tavily_and_cites_urls(monkeypatch):
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()))

    tavily_called = False

    def _forbid_tavily():
        nonlocal tavily_called
        tavily_called = True
        raise AssertionError("Tavily should not be called when all KB parts are supported")

    monkeypatch.setattr(main, "official_tavily_tool", _forbid_tavily)

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            return json.dumps({
                "parts": [
                    {
                        "part": "What does Depends do?",
                        "chunk": 1,
                        "quote": "Depends declares shared FastAPI dependencies so endpoints reuse database sessions",
                    },
                    {
                        "part": "What does BackgroundTasks do?",
                        "chunk": 2,
                        "quote": "BackgroundTasks runs non-blocking work after returning an HTTP response in FastAPI.",
                    },
                ]
            })

        return RunnableLambda(_call)

    def _power():
        return RunnableLambda(
            lambda _: (
                "Depends shares dependencies and BackgroundTasks runs work after the response.\n\n"
                "**Sources**\n"
                "- https://fastapi.tiangolo.com/tutorial/dependencies/\n"
                "- https://fastapi.tiangolo.com/tutorial/background-tasks/"
            )
        )

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "Compare Depends and BackgroundTasks"})
    assert tavily_called is False
    assert res["source"] == "knowledge_base"
    assert "https://fastapi.tiangolo.com/tutorial/dependencies/" in res["answer"]
    assert "https://fastapi.tiangolo.com/tutorial/background-tasks/" in res["answer"]


def test_sufficiency_partly_supported_searches_official_web_and_answers(monkeypatch):
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    searched_queries = []

    class _FakeTavily:
        def invoke(self, query):
            searched_queries.append(query)
            return {
                "results": [
                    {
                        "url": "https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/",
                        "content": "FastAPI cleans up dependencies with yield after sending the response.",
                    }
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _FakeTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            if "[Web Source" in txt:
                return json.dumps({
                    "parts": [
                        {
                            "part": "When does yield dependency cleanup run?",
                            "chunk": 1,
                            "quote": "FastAPI cleans up dependencies with yield after sending the response.",
                        }
                    ]
                })
            return json.dumps({
                "parts": [
                    {
                        "part": "What does Depends do?",
                        "chunk": 1,
                        "quote": "Depends declares shared FastAPI dependencies",
                    },
                    {
                        "part": "When does yield dependency cleanup run?",
                        "chunk": None,
                        "quote": None,
                    },
                ]
            })

        return RunnableLambda(_call)

    def _power():
        return RunnableLambda(
            lambda _: (
                "Depends shares dependencies, and yield dependencies clean up after the response.\n\n"
                "**Sources**\n"
                "- https://fastapi.tiangolo.com/tutorial/dependencies/\n"
                "- https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/"
            )
        )

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "What does Depends do and when does yield dependency cleanup run?"})
    assert searched_queries == ["When does yield dependency cleanup run?"]
    assert res["source"] == "kb_and_web"
    assert "https://fastapi.tiangolo.com/tutorial/dependencies/" in res["answer"]
    assert "https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/" in res["answer"]


def test_sufficiency_partly_supported_refuses_unverified_part(monkeypatch):
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _EmptyTavily:
        def invoke(self, query):
            return {"results": []}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _EmptyTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            return json.dumps({
                "parts": [
                    {"part": "What is Depends?", "chunk": 1, "quote": "Depends declares shared FastAPI dependencies"},
                    {"part": "Internal Starlette C-extension layout?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(
            lambda _: "Depends declares shared dependencies.\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"
        ),
    )

    res = main.build_pipeline().invoke({"question": "What is Depends and what is internal Starlette C-extension layout?"})
    assert res["source"] == "partial_sufficiency"
    assert "https://fastapi.tiangolo.com/tutorial/dependencies/" in res["answer"]
    assert "I couldn't find this in the official docs" in res["answer"]


def test_sufficiency_nothing_supported_refuses_without_power_llm(monkeypatch):
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _EmptyTavily:
        def invoke(self, query):
            return {"results": []}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _EmptyTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            return json.dumps({"parts": [{"part": "Undocumented detail", "chunk": None, "quote": None}]})

        return RunnableLambda(_call)

    def _forbid_power():
        raise AssertionError("power_llm should not be called when zero parts are supported")

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _forbid_power)

    res = main.build_pipeline().invoke({"question": "Explain FastAPI internal undocumented scheduler queue"})
    assert res["source"] == "sufficiency_refusal"
    assert res["answer"] == "I couldn't find this in the official docs."


def test_sufficiency_made_up_quote_rejected_by_verifier(monkeypatch):
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _EmptyTavily:
        def invoke(self, query):
            return {"results": []}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _EmptyTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            return json.dumps({
                "parts": [
                    {
                        "part": "Does Depends persist across server restarts?",
                        "chunk": 1,
                        "quote": "Depends automatically persists state in Redis forever.",
                    }
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", lambda: RunnableLambda(lambda _: "SHOULD NOT RUN"))

    res = main.build_pipeline().invoke({"question": "Does Depends persist across server restarts?"})
    assert res["source"] == "sufficiency_refusal"
    assert res["answer"] == "I couldn't find this in the official docs."


def test_sufficiency_invalid_json_treated_as_unanswered(monkeypatch):
    monkeypatch.setattr(main, "FAST_PATH_ROUTING", False)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _EmptyTavily:
        def invoke(self, query):
            return {"results": []}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _EmptyTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            return '{"parts": [{"part": "broken", "chunk": 1, "quote":'  # invalid truncated JSON

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", lambda: RunnableLambda(lambda _: "SHOULD NOT RUN"))

    res = main.build_pipeline().invoke({"question": "What does Depends do?"})
    assert res["source"] == "sufficiency_refusal"
    assert res["unanswered_parts"] == ["What does Depends do?"]
    assert res["answer"] == "I couldn't find this in the official docs."


def test_fast_path_skips_grader_for_simple_well_covered_query(monkeypatch):
    monkeypatch.setattr(main, "FAST_PATH_ROUTING", True)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    def _forbid_grader():
        raise AssertionError("fast_llm grader should be skipped on the fast path")

    monkeypatch.setattr(main, "fast_llm", _forbid_grader)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "Fast path answer.\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"),
    )

    res = main.build_pipeline().invoke({"question": "What is Depends?"})
    assert res["route_tier"] == "fast"
    assert res["source"] == "knowledge_base"
    assert "Fast path answer." in res["answer"]


def test_parallel_official_search_runs_subqueries_concurrently(monkeypatch):
    import threading

    active = 0
    max_active = 0
    lock = threading.Lock()

    class _SlowTavily:
        def invoke(self, query):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.08)
            with lock:
                active -= 1
            return {
                "results": [
                    {
                        "url": f"https://go.dev/doc/{query.split()[0].lower()}",
                        "content": f"Official docs for {query}",
                    }
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _SlowTavily())
    monkeypatch.setattr(main, "DEEP_PATH_TIMEOUT_S", 5.0)
    res = main.official_tavily_search_node({
        "question": "Part A and Part B",
        "unanswered_parts": ["Goroutines guide", "Context package"],
        "deep_deadline": time.monotonic() + 5.0,
    })
    assert max_active == 2
    assert res["timed_out_parts"] == []
    assert "[Web Source 1]" in res["web_context"]
    assert "[Web Source 2]" in res["web_context"]


def test_deep_path_timeout_returns_verified_kb_part_and_marks_unverified(monkeypatch):
    monkeypatch.setattr(main, "DEEP_PATH_TIMEOUT_S", 0.08)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _HangingTavily:
        def invoke(self, query):
            time.sleep(0.6)
            return {"results": [{"url": "https://fastapi.tiangolo.com/late", "content": "Late answer"}]}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _HangingTavily())

    def _fast():
        def _call(prompt_val):
            return json.dumps({
                "parts": [
                    {"part": "What does Depends do?", "chunk": 1, "quote": "Depends declares shared FastAPI dependencies"},
                    {"part": "Undocumented cancellation edge case?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "Depends declares shared dependencies.\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"),
    )

    res = main.build_pipeline().invoke({"question": "What does Depends do and what is the cancellation edge case?"})
    assert res["source"] == "partial_sufficiency"
    assert res["timed_out_parts"] == ["Undocumented cancellation edge case?"]
    assert "timed out" in res["answer"].lower()
    assert "still unverified" in res["answer"].lower()


def test_answer_cache_keyed_by_language_and_version():
    main.clear_answer_cache()
    try:
        main.store_cached_answer(
            "How do goroutines work in Go?",
            {
                "answer": "Go 1.24 goroutines answer.\n\n**Sources**\n- https://go.dev/doc/effective_go",
                "source": "knowledge_base",
                "kb_context": "[KB Source 1] Go v1.24",
                "unanswered_parts": [],
                "timed_out_parts": [],
            },
        )
        # Same language + default version hits cache
        hit = main.lookup_cached_answer("How do goroutines work in Go?")
        assert hit is not None
        assert hit["cache_hit"] is True
        assert "Go 1.24" in hit["answer"]

        # Different explicit version must NOT reuse Go 1.24 entry
        assert main.lookup_cached_answer("How do goroutines work in Go 1.20?") is None
        # Different language must NOT collide
        assert main.lookup_cached_answer("What does lru_cache cache in Python?") is None
    finally:
        main.clear_answer_cache()


def test_stream_ask_emits_partial_kb_before_external_search(monkeypatch):
    main.clear_answer_cache()
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    search_started_at_event = None
    events: list[tuple[str, object]] = []

    class _FakeTavily:
        def invoke(self, query):
            nonlocal search_started_at_event
            search_started_at_event = len(events)
            return {
                "results": [
                    {
                        "url": "https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/",
                        "content": "FastAPI cleans up dependencies with yield after sending the response.",
                    }
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _FakeTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "[Web Source" in txt:
                return json.dumps({
                    "parts": [
                        {
                            "part": "When does yield cleanup run?",
                            "chunk": 1,
                            "quote": "FastAPI cleans up dependencies with yield after sending the response.",
                        }
                    ]
                })
            return json.dumps({
                "parts": [
                    {"part": "What does Depends do?", "chunk": 1, "quote": "Depends declares shared FastAPI dependencies"},
                    {"part": "When does yield cleanup run?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "Verified response.\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"),
    )

    try:
        for ev in main.stream_ask("What does Depends do and when does yield cleanup run?", use_cache=False):
            events.append(ev)

        token_stream = [p for k, p in events if k == "token"]
        joined = "".join(str(t) for t in token_stream)
        assert "Verified response." in joined
        assert "Checking official docs & GitHub issues" in joined
        # Early KB answer token must be emitted BEFORE Tavily web search executes
        early_token_idx = next(i for i, (k, p) in enumerate(events) if k == "token" and "Verified response." in str(p))
        assert search_started_at_event is not None
        assert early_token_idx < search_started_at_event
    finally:
        main.clear_answer_cache()


def test_answer_prompts_ban_inventing_unretrieved_parameters():
    for prompt_obj in (main._KB_ANS, main._SUFFICIENCY_ANS, main._PARTIAL_STREAM_ANS):
        sys_msg = prompt_obj.messages[0].prompt.template
        assert "NEVER invent" in sys_msg
        assert "keyword arguments" in sys_msg
        assert "route paths" in sys_msg or "route path" in sys_msg


def test_frontend_handles_partial_sufficiency_and_refusal():
    from pathlib import Path

    js = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text(encoding="utf-8")
    assert 'case "partial_sufficiency"' in js
    assert 'case "sufficiency_refusal"' in js
    assert "Partial Verified Docs" in js
    assert "Not Found in Official Docs" in js


def test_stream_ask_followup_excludes_already_answered_kb_blocks(monkeypatch):
    main.clear_answer_cache()
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _FakeTavily:
        def invoke(self, query):
            return {
                "results": [
                    {
                        "url": "https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/",
                        "content": "FastAPI cleans up dependencies with yield after sending the response.",
                    }
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _FakeTavily())

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "[Web Source" in txt:
                return json.dumps({
                    "parts": [
                        {
                            "part": "Why use yield dependencies?",
                            "chunk": 1,
                            "quote": "FastAPI cleans up dependencies with yield after sending the response.",
                        }
                    ]
                })
            return json.dumps({
                "parts": [
                    {"part": "What does Depends do?", "chunk": 1, "quote": "Depends declares shared FastAPI dependencies"},
                    {"part": "Why use yield dependencies?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    captured_prompts = []

    def _power():
        def _call(prompt_val):
            captured_prompts.append(prompt_val.to_string())
            return "Scoped chunk answer.\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    try:
        list(main.stream_ask("What does Depends do and why use yield dependencies?", use_cache=False))
        assert len(captured_prompts) == 2
        early_prompt, followup_prompt = captured_prompts
        assert "[KB Source 1]" in early_prompt
        assert "[Web Source 1]" in followup_prompt
        assert "[KB Source 1]" not in followup_prompt
        assert "What does Depends do?" in followup_prompt.split("Verified Context:")[0]
    finally:
        main.clear_answer_cache()


def test_fast_path_unretrieved_code_escalates_to_deep_path(monkeypatch):
    monkeypatch.setattr(main, "FAST_PATH_ROUTING", True)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _EmptyTavily:
        def invoke(self, query):
            return {"results": []}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _EmptyTavily())

    def _fast():
        def _call(prompt_val):
            return json.dumps({
                "parts": [
                    {"part": "What does Depends do?", "chunk": 1, "quote": "Depends declares shared FastAPI dependencies"}
                ]
            })

        return RunnableLambda(_call)

    power_calls = 0

    def _power():
        def _call(prompt_val):
            nonlocal power_calls
            power_calls += 1
            if power_calls % 2 == 1:
                # Fast path invents unretrieved parameter, route, and helper symbol
                return (
                    '```python\n@app.get("/users/{username}")\ndef read_user(x: str = Path(..., min_length=3)):\n'
                    "    return FakeHelper(x)\n```\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"
                )
            return "Depends declares shared FastAPI dependencies.\n\n**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "What does Depends do?"})
    assert power_calls == 2
    assert res["route_tier"] == "deep"
    assert "FakeHelper" not in res["answer"]

    events = list(main.stream_ask("What does Depends do?", use_cache=False))
    statuses = [p for k, p in events if k == "status"]
    assert any("switching to Deep Path" in str(s) for s in statuses)


def test_official_web_preserves_explanation_past_820_chars_without_loosening_quotes(monkeypatch):
    long_content = ("Intro nav header. " * 48) + "Each goroutine runs concurrently on a lightweight thread."

    class _FakeTavily:
        def invoke(self, query):
            return {
                "results": [
                    {"url": "https://go.dev/doc/effective_go", "content": long_content}
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _FakeTavily())
    res = main.official_tavily_search_node({
        "question": "How do goroutines run in Go?",
        "unanswered_parts": ["How do goroutines run in Go?"],
    })
    chunks = main._extract_numbered_chunks(res["web_context"], "Web Source")
    assert main._verify_quote_in_chunk(
        "Each goroutine runs concurrently on a lightweight thread.", 1, chunks
    )
    assert main._verify_quote_in_chunk("paraphrased ungrounded claim", 1, chunks) is False
    assert "instead of" in main._KB_SUFFICIENCY_PROMPT.messages[0].prompt.template

    # Curly quotes and escaped markdown punctuation from Tavily .md results match verbatim ASCII quotes
    md_chunks = {
        1: {
            "url": "https://react.dev/learn/scaling-up-with-reducer-and-context",
            "body": "Each handler calls \\`setTasks\\` without \u201cprop drilling\u201d in a component\u2019s tree.",
        }
    }
    assert main._verify_quote_in_chunk(
        'Each handler calls `setTasks` without "prop drilling" in a component\'s tree.', 1, md_chunks
    )
    assert main._verify_quote_in_chunk("fabricated prop drilling explanation", 1, md_chunks) is False


def test_api_chat_uses_exact_only_answer_cache(monkeypatch):
    from fastapi.testclient import TestClient

    import server

    main.clear_answer_cache()
    calls = 0

    class _FakePipeline:
        def invoke(self, payload):
            nonlocal calls
            calls += 1
            return {
                "answer": f"Verified answer #{calls}.\n\n**Sources**\n- https://react.dev/reference/react/useMemo",
                "source": "knowledge_base",
                "kb_score": 9,
                "kb_score_detail": "avg_composite=0.800",
                "kb_context": "[KB Source 1] React v19.3",
                "unanswered_parts": [],
                "timed_out_parts": [],
            }

    monkeypatch.setattr(server, "pipeline", _FakePipeline())
    client = TestClient(server.app)
    try:
        r1 = client.post("/api/chat", json={"question": "What does useMemo cache in React?"})
        assert r1.status_code == 200
        assert calls == 1
        assert "Verified answer #1." in r1.json()["answer"]

        # Exact normalized repeat (case, punctuation, extra whitespace) hits cache without invoking pipeline
        r2 = client.post("/api/chat", json={"question": "  what does usememo   cache in react  "})
        assert r2.status_code == 200
        assert calls == 1
        assert r2.json()["answer"] == r1.json()["answer"]

        # Paraphrase with high token overlap must NOT hit exact_only cache in /api/chat
        assert main.lookup_cached_answer("What does React useMemo cache?", exact_only=False) is not None
        assert main.lookup_cached_answer("What does React useMemo cache?", exact_only=True) is None
        r3 = client.post("/api/chat", json={"question": "What does React useMemo cache?"})
        assert r3.status_code == 200
        assert calls == 2
    finally:
        main.clear_answer_cache()


def test_vague_controllers_query_asks_clarifying_question_instead_of_steam(monkeypatch):
    def _clarifying_fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "clarify"
            return "Could you clarify whether you mean Express/FastAPI route controllers or React controlled components?"

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _clarifying_fast)
    res = main.guardrail_node({"question": "Tell how can i work round myself with controllers"})
    assert res["is_relevant"] is False
    assert res["source"] == "clarification"
    assert "?" in res["answer"]

    # Even if fast_llm fails or misses "clarify", ambiguous "controllers" without stack terms still clarifies
    monkeypatch.setattr(main, "fast_llm", lambda: RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("offline"))))
    res_fallback = main.guardrail_node({"question": "Tell how can i work round myself with controllers"})
    assert res_fallback["is_relevant"] is False
    assert res_fallback["source"] == "clarification"
    assert "Express" in res_fallback["answer"] or "React" in res_fallback["answer"]


def test_normal_short_questions_still_pass_guardrail(monkeypatch):
    monkeypatch.setattr(
        main,
        "fast_llm",
        lambda: RunnableLambda(lambda _: (_ for _ in ()).throw(AssertionError("clear short queries skip LLM"))),
    )
    for q in [
        "How does net/http work in Go?",
        "How does Virtual Threads work in Java?",
        "How does CORS work?",
        "What is consistent hashing in system design?",
        "How does Depends work?",
        "How does Redis Pub/Sub work?",
        "How does Node.js event loop work?",
        "What is a primary key?",
    ]:
        res = main.guardrail_node({"question": q})
        assert res == {"is_relevant": True}, f"Short question blocked unexpectedly: {q}"


def test_sufficiency_is_only_pipeline_and_filters_non_official_domains(monkeypatch):
    compiled = main.build_pipeline()
    node_names = set(compiled.nodes.keys())
    for removed in ("tavily_search", "web_evaluate", "web_answer", "deep_research", "final_answer"):
        assert removed not in node_names
    assert not hasattr(main, "tavily_search_node")
    assert not hasattr(main, "web_evaluate_node")
    assert not hasattr(main, "deep_research_node")

    class _FakeMixedTavily:
        def invoke(self, query):
            return {
                "results": [
                    {"url": "https://store.steampowered.com/app/12345/controllers", "content": "Steam controller setup guide."},
                    {"url": "https://developer.mozilla.org/es/docs/Web/JavaScript/Guide/Closures", "content": "Spanish closure doc."},
                    {"url": "https://medium.com/random-blog/react-controllers", "content": "Blog post."},
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda max_results=3: _FakeMixedTavily())
    web_res = main.official_tavily_search_node({
        "question": "How do controllers work?",
        "unanswered_parts": ["How do controllers work?"],
    })
    assert web_res["web_context"] == ""


def test_tavily_allows_official_frontend_integration_doc_for_accepted_backend_query(monkeypatch):
    class _FakeIntegrationTavily:
        def invoke(self, query):
            return {
                "results": [
                    {
                        "url": "https://react.dev/reference/react/useActionState",
                        "content": "useActionState submits form actions to a backend endpoint.",
                    },
                    {
                        "url": "https://random-blog.example.com/cors",
                        "content": "Unofficial blog post.",
                    },
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda max_results=3: _FakeIntegrationTavily())
    web_res = main.official_tavily_search_node({
        "question": "How does FastAPI CORS work with React form actions?",
        "unanswered_parts": ["How does React form action submit to backend?"],
    })
    assert "https://react.dev/reference/react/useActionState" in web_res["web_context"]
    assert "random-blog.example.com" not in web_res["web_context"]


def test_strict_grading_refuses_ungrounded_generated_code_without_retrying(monkeypatch):
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    def _forbid_tavily():
        raise AssertionError("Tavily should not be called when KB part passed quote grading")

    monkeypatch.setattr(main, "official_tavily_tool", _forbid_tavily)

    def _fast():
        return RunnableLambda(
            lambda _: json.dumps({
                "parts": [
                    {
                        "part": "What does Depends do?",
                        "chunk": 1,
                        "quote": "Depends declares shared FastAPI dependencies",
                    }
                ]
            })
        )

    power_calls = 0

    def _power():
        def _call(_prompt_val):
            nonlocal power_calls
            power_calls += 1
            return (
                '```python\n@app.get("/fabricated-route")\n'
                "def fake_ep(secret_flag: int = 999):\n    return InventedHelper(secret_flag)\n```\n\n"
                "**Sources**\n- https://fastapi.tiangolo.com/tutorial/dependencies/"
            )

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "What does Depends do?"})
    assert power_calls == 1
    assert res["source"] == "sufficiency_refusal"
    assert res["answer"] == "I couldn't find this in the official docs."


def test_steam_xbox_controller_blocked_while_kb_controller_stays_in_backend_clusters(monkeypatch):
    monkeypatch.setattr(main, "fast_llm", lambda: RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("offline"))))

    for ood in [
        "How do I connect my Xbox controller to Steam?",
        "My gamepad joystick is drifting on Steam",
    ]:
        blocked = main.guardrail_node({"question": ood})
        assert blocked["is_relevant"] is False
        assert blocked["source"] == "guardrail"

    in_kb = main.guardrail_node({"question": "How does AbortController work in Node.js HTTP requests?"})
    assert in_kb == {"is_relevant": True}

    clarify = main.guardrail_node({"question": "How should I structure a controller?"})
    assert clarify["is_relevant"] is False
    assert clarify["source"] == "clarification"
    assert "steam" not in clarify["answer"].lower()
    assert "xbox" not in clarify["answer"].lower()
    assert "Spring Boot" in clarify["answer"] or "Express" in clarify["answer"]
