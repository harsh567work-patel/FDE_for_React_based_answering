"""
Full-Stack Documentation Engine — v2 (Optimized)
=================================================
Two-model architecture  +  deterministic KB scoring  +  sufficiency verification.

Models
------
FAST  → qwen/qwen3.8-27b      guardrail · evidence quote grading
POWER → openai/gpt-oss-120b   answer generation only
NONE  → KB scoring             deterministic — zero LLM calls
"""

import os
import re
import time
from collections.abc import Iterator
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from cache import (
    _ANSWER_CACHE as _ANSWER_CACHE,
)
from cache import (
    _TECH_SIGNATURES as _TECH_SIGNATURES,
)
from cache import (
    PINNED_VERSIONS as PINNED_VERSIONS,
)
from cache import (
    _cache_norm_question as _cache_norm_question,
)
from cache import (
    _detect_lang_and_version as _detect_lang_and_version,
)
from cache import (
    _detect_technologies as _detect_technologies,
)
from cache import (
    clear_answer_cache as clear_answer_cache,
)
from cache import (
    lookup_cached_answer as lookup_cached_answer,
)
from cache import (
    store_cached_answer as store_cached_answer,
)
from guardrail import (
    _CAPABILITY_PROMPT as _CAPABILITY_PROMPT,
)
from guardrail import (
    _CLARIFY_PROMPT as _CLARIFY_PROMPT,
)
from guardrail import (
    _GUARD_PROMPT as _GUARD_PROMPT,
)
from guardrail import (
    guardrail_node as guardrail_node,
)
from knowledge_base.vector_store import init_vector_store
from retrieval import (
    _BASE_ANS_RULES as _BASE_ANS_RULES,
)
from retrieval import (
    _GROUNDING_BUILTIN_IGNORE as _GROUNDING_BUILTIN_IGNORE,
)
from retrieval import (
    _KB_ANS as _KB_ANS,
)
from retrieval import (
    _fast_path_answer_grounded as _fast_path_answer_grounded,
)
from retrieval import (
    kb_answer_node as kb_answer_node,
)
from retrieval import (
    kb_search_node as kb_search_node,
)
from routing import (
    _MULTIPART_RE as _MULTIPART_RE,
)
from routing import (
    _is_multi_part_question as _is_multi_part_question,
)
from routing import (
    _should_use_fast_path as _should_use_fast_path,
)
from routing import (
    route_fast_answer as route_fast_answer,
)
from routing import (
    route_guardrail as route_guardrail,
)
from routing import (
    route_kb as route_kb,
)
from routing import (
    route_kb_sufficiency as route_kb_sufficiency,
)
from sufficiency import (
    _KB_SUFFICIENCY_PROMPT as _KB_SUFFICIENCY_PROMPT,
)
from sufficiency import (
    _OFFICIAL_DOMAIN_SET as _OFFICIAL_DOMAIN_SET,
)
from sufficiency import (
    _PARTIAL_STREAM_ANS as _PARTIAL_STREAM_ANS,
)
from sufficiency import (
    _SUFFICIENCY_ANS as _SUFFICIENCY_ANS,
)
from sufficiency import (
    _WEB_SUFFICIENCY_PROMPT as _WEB_SUFFICIENCY_PROMPT,
)
from sufficiency import (
    OFFICIAL_DOMAINS as OFFICIAL_DOMAINS,
)
from sufficiency import (
    _extract_numbered_chunks as _extract_numbered_chunks,
)
from sufficiency import (
    _format_unanswered_lines as _format_unanswered_lines,
)
from sufficiency import (
    _format_verified_block as _format_verified_block,
)
from sufficiency import (
    _grade_parts_against_context as _grade_parts_against_context,
)
from sufficiency import (
    _is_official_url as _is_official_url,
)
from sufficiency import (
    _norm_quote_text as _norm_quote_text,
)
from sufficiency import (
    _parse_nested_json as _parse_nested_json,
)
from sufficiency import (
    _search_single_official_part as _search_single_official_part,
)
from sufficiency import (
    _verify_quote_in_chunk as _verify_quote_in_chunk,
)
from sufficiency import (
    kb_sufficiency_node as kb_sufficiency_node,
)
from sufficiency import (
    official_tavily_search_node as official_tavily_search_node,
)
from sufficiency import (
    official_tavily_tool as official_tavily_tool,
)
from sufficiency import (
    sufficiency_answer_node as sufficiency_answer_node,
)
from sufficiency import (
    web_sufficiency_node as web_sufficiency_node,
)

load_dotenv()

# ━━━━━━━━━━━━━━━━━━━━━━━  CONFIG  ━━━━━━━━━━━━━━━━━━━━━━━━━━━

FAST_MODEL   = os.getenv("FAST_MODEL",   "qwen/qwen3.8-27b")
POWER_MODEL  = os.getenv("POWER_MODEL",  "openai/gpt-oss-120b")
FAST_PATH_ROUTING = os.getenv("FAST_PATH_ROUTING", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_ANSWER_CACHE = os.getenv("ENABLE_ANSWER_CACHE", "true").strip().lower() in {"1", "true", "yes", "on"}
DEEP_PATH_TIMEOUT_S = float(os.getenv("DEEP_PATH_TIMEOUT_S", "15.0"))

KB_SCORE_THRESHOLD  = 7        # ≥ 7 → strong KB score
MIN_FAST_KW         = float(os.getenv("MIN_FAST_KW", "0.50"))  # lexical guard against single-keyword traps
KB_TOP_K            = 6        # diverse chunks passed to answer LLM
KB_CANDIDATE_K      = 16       # candidate pool fetched from Qdrant

MAX_KB_CTX        = 5600           # chars sent to answer LLM (preserves all 6 source headers + URLs)
MAX_CHUNK_CTX     = 820            # per-chunk body cap so later sources aren't truncated
MAX_WEB_CHUNK_CTX = 1400           # per-web-snippet cap so intro headers don't clip key sentences

ALLOWED_DOMAINS = (
    "React, FastAPI, Pydantic, Python, JavaScript, TypeScript, HTML, CSS, "
    "Express, Node.js, PostgreSQL, Git, and REST APIs"
)

# ━━━━━━━━━━━━━━━━━━━━━━━  STATE  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class PipelineState(TypedDict):
    question: str
    is_relevant: bool
    kb_context: str            # formatted KB chunks (with source info)
    kb_score: int              # deterministic 1-10
    kb_top_kw: float           # top chunk lexical token match ratio (0.0-1.0)
    kb_score_detail: str       # human-readable breakdown
    web_context: str           # formatted official web results
    supported_parts: list[dict]
    unanswered_parts: list[str]
    timed_out_parts: list[str]
    verified_context: str
    sufficiency_detail: str
    deep_deadline: float
    route_tier: str            # "fast" | "deep" | "cache" | "guardrail"
    cache_hit: bool
    answer: str
    source: str                # pipeline path label


# ━━━━━━━━━━━━━━━━━━━━━━  LAZY SINGLETONS  ━━━━━━━━━━━━━━━━━━━

_fast_llm = None
_power_llm = None
_vs = None


def fast_llm() -> ChatGroq:
    global _fast_llm
    if _fast_llm is None:
        _fast_llm = ChatGroq(model=FAST_MODEL, temperature=0)
    return _fast_llm


def power_llm() -> ChatGroq:
    global _power_llm
    if _power_llm is None:
        _power_llm = ChatGroq(model=POWER_MODEL, temperature=0)
    return _power_llm


def vs():
    global _vs
    if _vs is None:
        print("  ⏳ Loading embedding model + Qdrant connection …")
        _vs = init_vector_store()
    return _vs


# ━━━━━━━━━━━━━━━━━━━━━━━  HELPERS  ━━━━━━━━━━━━━━━━━━━━━━━━━━

def _trunc(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n… [truncated]"


def _clean_answer(text: str, fallback_urls: list[str] | None = None) -> str:
    """Strip model-emitted 【...】 citation tokens and guarantee a clean Sources footer."""
    extracted_urls: list[str] = []

    def _strip_marker(match: re.Match) -> str:
        inner = match.group(0)
        for u in re.findall(r"https?://[^\s】]+", inner):
            clean_u = u.rstrip(".,;)")
            if clean_u not in extracted_urls:
                extracted_urls.append(clean_u)
        return ""

    cleaned = re.sub(r"【[^】]*】", _strip_marker, text)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned).strip()

    has_sources_section = bool(re.search(r"(?im)^(?:#{1,4}\s*|\*{2})?sources?(?:\*{2})?:?", cleaned))
    if not has_sources_section:
        urls = extracted_urls or [u for u in (fallback_urls or []) if u]
        deduped = list(dict.fromkeys(urls))
        if deduped:
            bullets = "\n".join(f"- {u}" for u in deduped)
            cleaned = f"{cleaned}\n\n**Sources**\n{bullets}"
    return cleaned


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "do",
    "does", "for", "from", "how", "in", "instead", "into", "is", "it", "of",
    "on", "or", "should", "that", "the", "this", "to", "use", "using", "vs",
    "what", "when", "where", "which", "why", "with", "work", "works", "you",
})


def _tokenize(text: str) -> set[str]:
    """Extract normalized alphanumeric/underscore tokens excluding filler stopwords."""
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOPWORDS}


def _contains_term(text: str, term: str) -> bool:
    """Match a keyword on word/symbol boundaries so 'java' never matches 'javascript'."""
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))


def _norm_ws(text: str) -> str:
    """Collapse all whitespace runs into single spaces for quote verification."""
    return " ".join(text.split())


def _extract_context_urls(ctx: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"(?m)^URL:\s*(https?://\S+)", ctx)))


# ━━━━━━━━━━━━━━━━━━━  GRAPH ASSEMBLY  ━━━━━━━━━━━━━━━━━━━━━━

def build_pipeline():
    g = StateGraph(PipelineState)

    g.add_node("guardrail",              guardrail_node)
    g.add_node("kb_search",              kb_search_node)
    g.add_node("kb_answer",              kb_answer_node)
    g.add_node("kb_sufficiency",         kb_sufficiency_node)
    g.add_node("official_tavily_search", official_tavily_search_node)
    g.add_node("web_sufficiency",        web_sufficiency_node)
    g.add_node("sufficiency_answer",     sufficiency_answer_node)

    g.set_entry_point("guardrail")

    g.add_conditional_edges("guardrail", route_guardrail,
                            {"kb_search": "kb_search", END: END})

    g.add_conditional_edges("kb_search", route_kb,
                            {
                                "kb_answer": "kb_answer",
                                "kb_sufficiency": "kb_sufficiency",
                            })

    g.add_conditional_edges("kb_sufficiency", route_kb_sufficiency,
                            {
                                "sufficiency_answer": "sufficiency_answer",
                                "official_tavily_search": "official_tavily_search",
                            })

    g.add_edge("official_tavily_search", "web_sufficiency")
    g.add_edge("web_sufficiency", "sufficiency_answer")
    g.add_edge("sufficiency_answer", END)

    g.add_conditional_edges("kb_answer", route_fast_answer, {"kb_sufficiency": "kb_sufficiency", END: END})

    return g.compile()


# ━━━━━━━━━━━━━━━━━━━━━━━  CLI  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_LABELS = {
    "guardrail":           "⛔ Guardrail",
    "clarification":       "❓ Clarification Needed",
    "knowledge_base":      "📚 Knowledge Base",
    "kb_and_web":          "📚 KB + 🌐 Web",
    "partial_sufficiency": "⚖️ Partial Verified Docs",
    "sufficiency_refusal": "🚫 Not Found in Official Docs",
}


def stream_ask(question: str, use_cache: bool = True) -> Iterator[tuple[str, object]]:
    """
    Stream progress, tokens, and final state.
    Fast path: retrieve -> relevance rule -> stream KB answer.
    Deep path: grade KB -> stream any KB-supported part early -> announce search progress ->
               parallel official search + grade within DEEP_PATH_TIMEOUT_S -> stream addendum or refusal.
    """
    if use_cache:
        cached = lookup_cached_answer(question)
        if cached is not None:
            yield ("status", "💾 Cache Hit (language + version verified)")
            yield ("token", cached["answer"])
            yield ("done", cached)
            return

    state: PipelineState = {"question": question}  # type: ignore[typeddict-item]
    g_res = guardrail_node(state)
    state.update(g_res)
    if not state.get("is_relevant"):
        state["route_tier"] = "guardrail"
        yield ("token", state.get("answer", ""))
        yield ("done", dict(state))
        return

    kb_res = kb_search_node(state)
    state.update(kb_res)
    next_node = route_kb(state)

    if next_node == "kb_answer":
        state["route_tier"] = "fast"
        yield ("status", f"⚡ Fast Path (KB {state.get('kb_score', 0)}/10, single-topic match)")
        buf: list[str] = []
        for chunk in (_KB_ANS | power_llm() | StrOutputParser()).stream(
            {"q": question, "ctx": state["kb_context"]}
        ):
            buf.append(chunk)
        final_ans = _clean_answer("".join(buf), _extract_context_urls(state["kb_context"]))
        if FAST_PATH_ROUTING:
            grounded, missing_tokens = _fast_path_answer_grounded(final_ans, state["kb_context"])
            if not grounded:
                yield ("status", f"⚠️ Fast path used unretrieved code/values ({', '.join(missing_tokens[:3])}) → switching to Deep Path")
                next_node = "kb_sufficiency"
            else:
                yield ("token", final_ans)
        else:
            yield ("token", final_ans)
        if next_node == "kb_answer":
            state.update({"answer": final_ans, "source": "knowledge_base"})
            if use_cache:
                store_cached_answer(question, dict(state))
            yield ("done", dict(state))
            return

    # Deep path with early useful output + live progress
    state["route_tier"] = "deep"
    yield ("status", f"🔎 Deep Path (KB {state.get('kb_score', 0)}/10 → grading parts)")
    state.update(kb_sufficiency_node(state))
    kb_sup = list(state.get("supported_parts") or [])
    missing = list(state.get("unanswered_parts") or [])

    if not missing and kb_sup:
        sup_lines = "\n".join(f"- {p['part']} (supported by {p['source']}, URL: {p['url']})" for p in kb_sup)
        buf = []
        for chunk in (_SUFFICIENCY_ANS | power_llm() | StrOutputParser()).stream({
            "q": question,
            "supported": sup_lines,
            "unsupported": "— none —",
            "ctx": state.get("verified_context", ""),
        }):
            buf.append(chunk)
            yield ("token", chunk)
        final_ans = _clean_answer("".join(buf), [p["url"] for p in kb_sup])
        state.update({"answer": final_ans, "source": "knowledge_base"})
        if use_cache:
            store_cached_answer(question, dict(state))
        yield ("done", dict(state))
        return

    # Stream verified KB parts early before starting external search
    early_text = ""
    if kb_sup:
        sup_lines = "\n".join(f"- {p['part']} (supported by {p['source']}, URL: {p['url']})" for p in kb_sup)
        early_buf: list[str] = []
        for chunk in (_PARTIAL_STREAM_ANS | power_llm() | StrOutputParser()).stream({
            "already_answered": "— none —",
            "supported": sup_lines,
            "ctx": state.get("verified_context", ""),
        }):
            early_buf.append(chunk)
            yield ("token", chunk)
        early_text = _clean_answer("".join(early_buf), [p["url"] for p in kb_sup])

    topic_preview = "; ".join(missing[:2])
    progress_msg = f"\n\nChecking official docs & GitHub issues for: {topic_preview}…\n\n"
    yield ("status", progress_msg.strip())
    yield ("token", progress_msg)

    state.update(official_tavily_search_node(state))
    state.update(web_sufficiency_node(state))

    web_only_sup = [p for p in (state.get("supported_parts") or []) if p not in kb_sup]
    still_missing = list(state.get("unanswered_parts") or [])
    timed_out = set(state.get("timed_out_parts") or [])

    if not kb_sup and not web_only_sup:
        refusal = sufficiency_answer_node(state)
        state.update(refusal)
        yield ("token", state["answer"])
        yield ("done", dict(state))
        return

    followup_parts: list[str] = []
    if web_only_sup:
        web_lines = "\n".join(f"- {p['part']} (supported by {p['source']}, URL: {p['url']})" for p in web_only_sup)
        web_tags = {f"[{p['source']}]" for p in web_only_sup}
        web_only_blocks = [
            blk
            for blk in state.get("verified_context", "").split("\n\n---\n\n")
            if any(blk.startswith(tag) for tag in web_tags)
        ]
        followup_ctx = "\n\n---\n\n".join(web_only_blocks) if web_only_blocks else state.get("verified_context", "")
        already_lines = "\n".join(f"- {p['part']}" for p in kb_sup) if kb_sup else "— none —"
        web_raw = (_PARTIAL_STREAM_ANS | power_llm() | StrOutputParser()).invoke({
            "already_answered": already_lines,
            "supported": web_lines,
            "ctx": followup_ctx,
        })
        followup_ans = _clean_answer(web_raw, [p["url"] for p in web_only_sup])
        followup_parts.append(followup_ans)
        yield ("token", followup_ans)

    if still_missing:
        refusal_block = "**Unanswered Parts**\n" + _format_unanswered_lines(still_missing, timed_out)
        prefix = "\n\n" if followup_parts else ""
        followup_parts.append(refusal_block)
        yield ("token", prefix + refusal_block)

    combined_ans = "\n\n".join(part for part in [early_text, *followup_parts] if part)
    used_web = bool(web_only_sup)
    src = ("kb_and_web" if used_web else "partial_sufficiency") if still_missing else ("kb_and_web" if used_web else "knowledge_base")
    state.update({"answer": combined_ans, "source": src})
    if use_cache:
        store_cached_answer(question, dict(state))
    yield ("done", dict(state))


def main():
    print("=" * 60)
    print("  Full-Stack Documentation Engine  v2")
    print(f"  Fast: {FAST_MODEL}  |  Power: {POWER_MODEL}")
    print("=" * 60)
    print("Type 'quit' to stop.\n")

    while True:
        try:
            q = input("\n📝 Ask: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        t0 = time.time()
        result: dict = {}
        print("─" * 60)
        for kind, payload in stream_ask(q):
            if kind == "status":
                print(f"[{payload}]", flush=True)
            elif kind == "token":
                print(payload, end="", flush=True)
            elif kind == "done":
                result = payload  # type: ignore[assignment]
        print("\n" + "─" * 60)
        elapsed = time.time() - t0

        src = result.get("source", "?")
        tier = result.get("route_tier", "?")
        print(f"\n  Route     : {_LABELS.get(src, src)}  ({tier} path)")
        print(f"  Time      : {elapsed:.1f}s")

        if result.get("kb_score"):
            print(f"  KB Score  : {result['kb_score']}/10  "
                  f"{'✅ Strong' if result['kb_score'] >= KB_SCORE_THRESHOLD else '→ Fallback'}")
        if result.get("kb_score_detail"):
            for line in result["kb_score_detail"].split("\n"):
                print(f"    {line}")

        if result.get("sufficiency_detail"):
            print(f"  Verify    : {result['sufficiency_detail']}")


if __name__ == "__main__":
    main()
