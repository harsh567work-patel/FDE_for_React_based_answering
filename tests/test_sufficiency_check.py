"""Unit tests for SUFFICIENCY_CHECK pipeline gating, quote verification, and refusals."""

import json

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
            return '{"parts": [{"part": "broken", "chunk": 1, "quote":'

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
