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
                page_content="## useMemo\n\nuseMemo is a React Hook that lets you cache the result of a calculation between re-renders.",
                metadata={
                    "technology": "React",
                    "version": "19.3",
                    "url": "https://react.dev/reference/react/useMemo",
                    "section": "useMemo",
                    "tier": 1,
                },
            ),
            0.85,
        ),
        (
            Document(
                page_content="## useCallback\n\nuseCallback caches a function definition between re-renders.",
                metadata={
                    "technology": "React",
                    "version": "19.3",
                    "url": "https://react.dev/reference/react/useCallback",
                    "section": "useCallback",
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

    # Flat _extract_json fails on nested JSON, whereas _parse_nested_json succeeds
    assert main._extract_json(nested) == {}
    assert main._parse_nested_json("not json at all") is None


def test_sufficiency_all_supported_skips_tavily_and_cites_urls(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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
                        "part": "What does useMemo cache?",
                        "chunk": 1,
                        "quote": "cache the result of a calculation between re-renders",
                    },
                    {
                        "part": "What does useCallback cache?",
                        "chunk": 2,
                        "quote": "useCallback caches a function definition between re-renders.",
                    },
                ]
            })

        return RunnableLambda(_call)

    def _power():
        return RunnableLambda(
            lambda _: (
                "useMemo caches a calculation result and useCallback caches a function.\n\n"
                "**Sources**\n"
                "- https://react.dev/reference/react/useMemo\n"
                "- https://react.dev/reference/react/useCallback"
            )
        )

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "Compare useMemo and useCallback"})
    assert tavily_called is False
    assert res["source"] == "knowledge_base"
    assert "https://react.dev/reference/react/useMemo" in res["answer"]
    assert "https://react.dev/reference/react/useCallback" in res["answer"]


def test_sufficiency_partly_supported_searches_official_web_and_answers(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    searched_queries = []

    class _FakeTavily:
        def invoke(self, query):
            searched_queries.append(query)
            return {
                "results": [
                    {
                        "url": "https://react.dev/reference/rules/rules-of-hooks",
                        "content": "Don't call Hooks inside loops, conditions, or nested functions.",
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
                            "part": "Can Hooks be called in loops?",
                            "chunk": 1,
                            "quote": "Don't call Hooks inside loops, conditions, or nested functions.",
                        }
                    ]
                })
            return json.dumps({
                "parts": [
                    {
                        "part": "What does useMemo cache?",
                        "chunk": 1,
                        "quote": "cache the result of a calculation",
                    },
                    {
                        "part": "Can Hooks be called in loops?",
                        "chunk": None,
                        "quote": None,
                    },
                ]
            })

        return RunnableLambda(_call)

    def _power():
        return RunnableLambda(
            lambda _: (
                "useMemo caches calculation results, and Hooks must not be called in loops.\n\n"
                "**Sources**\n"
                "- https://react.dev/reference/react/useMemo\n"
                "- https://react.dev/reference/rules/rules-of-hooks"
            )
        )

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "What does useMemo cache and can Hooks be called in loops?"})
    assert searched_queries == ["Can Hooks be called in loops?"]
    assert res["source"] == "kb_and_web"
    assert "https://react.dev/reference/react/useMemo" in res["answer"]
    assert "https://react.dev/reference/rules/rules-of-hooks" in res["answer"]


def test_sufficiency_partly_supported_refuses_unverified_part(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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
                    {"part": "What is useMemo?", "chunk": 1, "quote": "cache the result of a calculation"},
                    {"part": "Internal Fiber memory layout?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(
            lambda _: "useMemo caches calculation results.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"
        ),
    )

    res = main.build_pipeline().invoke({"question": "What is useMemo and what is Fiber memory layout?"})
    assert res["source"] == "partial_sufficiency"
    assert "https://react.dev/reference/react/useMemo" in res["answer"]
    assert "I couldn't find this in the official docs" in res["answer"]


def test_sufficiency_nothing_supported_refuses_without_power_llm(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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

    res = main.build_pipeline().invoke({"question": "Explain React internal undocumented scheduler queue"})
    assert res["source"] == "sufficiency_refusal"
    assert res["answer"] == "I couldn't find this in the official docs."


def test_sufficiency_made_up_quote_rejected_by_verifier(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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
                        "part": "Does useMemo persist across browser reloads?",
                        "chunk": 1,
                        "quote": "useMemo automatically persists values in localStorage forever.",
                    }
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", lambda: RunnableLambda(lambda _: "SHOULD NOT RUN"))

    res = main.build_pipeline().invoke({"question": "Does useMemo persist across browser reloads?"})
    assert res["source"] == "sufficiency_refusal"
    assert res["answer"] == "I couldn't find this in the official docs."


def test_sufficiency_invalid_json_treated_as_unanswered(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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

    res = main.build_pipeline().invoke({"question": "What does useMemo do?"})
    assert res["source"] == "sufficiency_refusal"
    assert res["unanswered_parts"] == ["What does useMemo do?"]
    assert res["answer"] == "I couldn't find this in the official docs."


def test_sufficiency_flag_off_keeps_legacy_routing(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", False)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()))

    def _fast():
        def _call(prompt_val):
            txt = prompt_val.to_string()
            if "intake gatekeeper" in txt:
                return "relevant"
            raise AssertionError("kb_sufficiency should not run when SUFFICIENCY_CHECK is False")

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "Legacy KB answer.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"),
    )

    res = main.build_pipeline().invoke({"question": "What is useMemo?"})
    assert res["source"] == "knowledge_base"
    assert "Legacy KB answer." in res["answer"]


def test_fast_path_skips_grader_for_simple_well_covered_query(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
    monkeypatch.setattr(main, "FAST_PATH_ROUTING", True)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    def _forbid_grader():
        raise AssertionError("fast_llm grader should be skipped on the fast path")

    monkeypatch.setattr(main, "fast_llm", _forbid_grader)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "Fast path answer.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"),
    )

    res = main.build_pipeline().invoke({"question": "What is useMemo?"})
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
                        "url": f"https://react.dev/reference/{query.split()[0].lower()}",
                        "content": f"Official docs for {query}",
                    }
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _SlowTavily())
    monkeypatch.setattr(main, "DEEP_PATH_TIMEOUT_S", 5.0)
    res = main.official_tavily_search_node({
        "question": "Part A and Part B",
        "unanswered_parts": ["Hooks rules", "Server Actions"],
        "deep_deadline": time.monotonic() + 5.0,
    })
    assert max_active == 2
    assert res["timed_out_parts"] == []
    assert "[Web Source 1]" in res["web_context"]
    assert "[Web Source 2]" in res["web_context"]


def test_deep_path_timeout_returns_verified_kb_part_and_marks_unverified(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
    monkeypatch.setattr(main, "DEEP_PATH_TIMEOUT_S", 0.08)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _HangingTavily:
        def invoke(self, query):
            time.sleep(0.6)
            return {"results": [{"url": "https://react.dev/late", "content": "Late answer"}]}

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _HangingTavily())

    def _fast():
        def _call(prompt_val):
            return json.dumps({
                "parts": [
                    {"part": "What does useMemo cache?", "chunk": 1, "quote": "cache the result of a calculation"},
                    {"part": "Undocumented cancellation edge case?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "useMemo caches calculation results.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"),
    )

    res = main.build_pipeline().invoke({"question": "What does useMemo cache and what is the cancellation edge case?"})
    assert res["source"] == "partial_sufficiency"
    assert res["timed_out_parts"] == ["Undocumented cancellation edge case?"]
    assert "timed out" in res["answer"].lower()
    assert "still unverified" in res["answer"].lower()


def test_answer_cache_keyed_by_language_and_version():
    main.clear_answer_cache()
    try:
        main.store_cached_answer(
            "What does useMemo cache in React?",
            {
                "answer": "React 19.3 useMemo answer.\n\n**Sources**\n- https://react.dev/reference/react/useMemo",
                "source": "knowledge_base",
                "kb_context": "[KB Source 1] React v19.3",
                "unanswered_parts": [],
                "timed_out_parts": [],
            },
        )
        # Same language + default version hits cache
        hit = main.lookup_cached_answer("What does useMemo cache in React?")
        assert hit is not None
        assert hit["cache_hit"] is True
        assert "React 19.3" in hit["answer"]

        # Different explicit version must NOT reuse React 19.3 entry
        assert main.lookup_cached_answer("What does useMemo cache in React 18?") is None
        # Different language must NOT collide
        assert main.lookup_cached_answer("What does lru_cache cache in Python?") is None
    finally:
        main.clear_answer_cache()


def test_stream_ask_emits_partial_kb_before_external_search(monkeypatch):
    main.clear_answer_cache()
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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
                        "url": "https://react.dev/reference/rules/rules-of-hooks",
                        "content": "Don't call Hooks inside loops or conditions.",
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
                            "part": "Can Hooks run inside loops?",
                            "chunk": 1,
                            "quote": "Don't call Hooks inside loops or conditions.",
                        }
                    ]
                })
            return json.dumps({
                "parts": [
                    {"part": "What does useMemo cache?", "chunk": 1, "quote": "cache the result of a calculation"},
                    {"part": "Can Hooks run inside loops?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(
        main,
        "power_llm",
        lambda: RunnableLambda(lambda _: "Verified response.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"),
    )

    try:
        for ev in main.stream_ask("What does useMemo cache and can Hooks run inside loops?", use_cache=False):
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
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
    monkeypatch.setattr(main, "vs", lambda: _FakeVS(_make_kb_docs()[:1]))

    class _FakeTavily:
        def invoke(self, query):
            return {
                "results": [
                    {
                        "url": "https://react.dev/reference/eslint-plugin-react-hooks/lints/rules-of-hooks",
                        "content": "React relies on Hook call order to preserve state between renders.",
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
                            "part": "Why must Hooks not run in loops?",
                            "chunk": 1,
                            "quote": "React relies on Hook call order to preserve state between renders.",
                        }
                    ]
                })
            return json.dumps({
                "parts": [
                    {"part": "What does useMemo cache?", "chunk": 1, "quote": "cache the result of a calculation"},
                    {"part": "Why must Hooks not run in loops?", "chunk": None, "quote": None},
                ]
            })

        return RunnableLambda(_call)

    captured_prompts = []

    def _power():
        def _call(prompt_val):
            captured_prompts.append(prompt_val.to_string())
            return "Scoped chunk answer.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    try:
        list(main.stream_ask("What does useMemo cache and why must Hooks not run in loops?", use_cache=False))
        assert len(captured_prompts) == 2
        early_prompt, followup_prompt = captured_prompts
        assert "[KB Source 1]" in early_prompt
        assert "[Web Source 1]" in followup_prompt
        assert "[KB Source 1]" not in followup_prompt
        assert "What does useMemo cache?" in followup_prompt.split("Verified Context:")[0]
    finally:
        main.clear_answer_cache()


def test_fast_path_unretrieved_code_escalates_to_deep_path(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", True)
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
                    {"part": "What does useMemo cache?", "chunk": 1, "quote": "cache the result of a calculation"}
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
                    "    return FakeHelper(x)\n```\n\n**Sources**\n- https://react.dev/reference/react/useMemo"
                )
            return "useMemo caches calculation results.\n\n**Sources**\n- https://react.dev/reference/react/useMemo"

        return RunnableLambda(_call)

    monkeypatch.setattr(main, "fast_llm", _fast)
    monkeypatch.setattr(main, "power_llm", _power)

    res = main.build_pipeline().invoke({"question": "What does useMemo cache?"})
    assert power_calls == 2
    assert res["route_tier"] == "deep"
    assert "FakeHelper" not in res["answer"]

    events = list(main.stream_ask("What does useMemo cache?", use_cache=False))
    statuses = [p for k, p in events if k == "status"]
    assert any("switching to Deep Path" in str(s) for s in statuses)


def test_official_web_preserves_explanation_past_820_chars_without_loosening_quotes(monkeypatch):
    long_content = ("Intro nav header. " * 48) + "Put both tasks state and dispatch into context to avoid prop drilling."

    class _FakeTavily:
        def invoke(self, query):
            return {
                "results": [
                    {"url": "https://react.dev/learn/scaling-up-with-reducer-and-context", "content": long_content}
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda: _FakeTavily())
    res = main.official_tavily_search_node({
        "question": "When combine useReducer with useContext?",
        "unanswered_parts": ["When combine useReducer with useContext?"],
    })
    chunks = main._extract_numbered_chunks(res["web_context"], "Web Source")
    assert main._verify_quote_in_chunk(
        "Put both tasks state and dispatch into context to avoid prop drilling.", 1, chunks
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
        "What is a div?",
        "What is a closure?",
        "How does CORS work?",
        "What is useMemo?",
        "How does Depends work?",
        "What is git rebase?",
        "How do Promises work?",
        "What is a primary key?",
    ]:
        res = main.guardrail_node({"question": q})
        assert res == {"is_relevant": True}, f"Short question blocked unexpectedly: {q}"


def test_legacy_web_path_rejects_non_official_sources(monkeypatch):
    monkeypatch.setattr(main, "SUFFICIENCY_CHECK", False)

    class _FakeMixedTavily:
        def invoke(self, query):
            return {
                "results": [
                    {"url": "https://store.steampowered.com/app/12345/controllers", "content": "Steam controller setup guide."},
                    {"url": "https://steamcommunity.com/sharedfiles/filedetails/?id=999", "content": "Use Big Picture mode."},
                    {"url": "https://medium.com/random-blog/react-controllers", "content": "Blog post."},
                ]
            }

    monkeypatch.setattr(main, "official_tavily_tool", lambda max_results=5: _FakeMixedTavily())
    monkeypatch.setattr(main, "fast_llm", lambda: RunnableLambda(lambda _: "controllers query"))
    monkeypatch.setattr(main, "power_llm", lambda: RunnableLambda(lambda _: (_ for _ in ()).throw(AssertionError("should refuse instead of hallucinating"))))

    web_res = main.tavily_search_node({"question": "How do controllers work?"})
    assert "steampowered.com" not in web_res["web_context"]
    assert "steamcommunity.com" not in web_res["web_context"]
    assert web_res["web_context"] == "No official documentation results found."

    eval_res = main.web_evaluate_node({"question": "How do controllers work?", "web_context": web_res["web_context"]})
    assert eval_res["web_score"] == 1

    deep_res = main.deep_research_node({"question": "How do controllers work?"})
    assert "steampowered.com" not in deep_res["deep_context"]
    assert deep_res["deep_context"] == "No official documentation results found."

    final_res = main.final_answer_node({
        "question": "How do controllers work?",
        "kb_score": 3,
        "kb_context": "",
        "web_context": web_res["web_context"],
        "deep_context": deep_res["deep_context"],
    })
    assert final_res["source"] == "sufficiency_refusal"
    assert final_res["answer"] == "I couldn't find this in the official docs."
