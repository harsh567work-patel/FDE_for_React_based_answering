"""Unit tests for SUFFICIENCY_CHECK pipeline gating, quote verification, and refusals."""

from langchain_core.documents import Document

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
