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

import concurrent.futures
import json
import os
import re
import time
from collections.abc import Iterator
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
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

OFFICIAL_DOMAINS = [
    "react.dev",
    "fastapi.tiangolo.com",
    "pydantic.dev",
    "docs.pydantic.dev",
    "docs.python.org",
    "peps.python.org",
    "developer.mozilla.org",
    "tc39.es",
    "typescriptlang.org",
    "www.typescriptlang.org",
    "html.spec.whatwg.org",
    "drafts.csswg.org",
    "expressjs.com",
    "nodejs.org",
    "postgresql.org",
    "www.postgresql.org",
    "git-scm.com",
    "httpwg.org",
    "rfc-editor.org",
    "www.rfc-editor.org",
]
_OFFICIAL_DOMAIN_SET = frozenset(OFFICIAL_DOMAINS)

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


def _parse_nested_json(text: str) -> dict | None:
    """Parse nested JSON objects from LLM output, returning None if invalid."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        parsed = json.loads(cleaned, strict=False)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder(strict=False)
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                parsed, _ = decoder.raw_decode(cleaned, i)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _extract_numbered_chunks(ctx: str, label_prefix: str = "KB Source") -> dict[int, dict[str, str]]:
    """Extract {chunk_num: {'url': ..., 'body': ...}} from formatted KB/Web context."""
    chunks: dict[int, dict[str, str]] = {}
    pattern = re.compile(
        rf"\[{re.escape(label_prefix)}\s+(\d+)\][^\n]*\nURL:\s*([^\n]*)\n([\s\S]*?)(?=\n\n---\n\n\[{re.escape(label_prefix)}\s+\d+\]|\Z)"
    )
    for m in pattern.finditer(ctx):
        num = int(m.group(1))
        url = m.group(2).strip()
        body = m.group(3).strip()
        chunks[num] = {"url": url, "body": body}
    return chunks


def _norm_quote_text(text: str) -> str:
    """Normalize whitespace, typographic quotes/dashes, and markdown punctuation escapes for verbatim matching."""
    cleaned = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
    )
    cleaned = re.sub(r"\\+([`*_{}\[\]()#+\-.!~<>\"'])", r"\1", cleaned)
    cleaned = re.sub(r"\\+", " ", cleaned)
    return _norm_ws(cleaned)


def _verify_quote_in_chunk(
    quote: str | None,
    chunk_num: int | str | None,
    chunks: dict[int, dict[str, str]],
) -> bool:
    """Confirm quote appears verbatim (ignoring whitespace/punctuation style) inside the specified chunk."""
    if not isinstance(quote, str) or chunk_num is None or isinstance(chunk_num, bool):
        return False
    try:
        idx = int(chunk_num)
    except (TypeError, ValueError):
        return False
    if idx not in chunks:
        return False
    norm_quote = _norm_quote_text(quote)
    if len(norm_quote) < 4:
        return False
    return norm_quote in _norm_quote_text(chunks[idx]["body"])


def _extract_context_urls(ctx: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"(?m)^URL:\s*(https?://\S+)", ctx)))


def _is_official_url(url: str) -> bool:
    """Return True only when url hostname belongs strictly to _OFFICIAL_DOMAIN_SET."""
    clean = (url or "").strip()
    if not clean:
        return False
    host = re.sub(r"^https?://", "", clean).split("/")[0].split(":")[0].lower()
    if host not in _OFFICIAL_DOMAIN_SET:
        return False
    if host == "developer.mozilla.org":
        path_match = re.match(r"^https?://[^/]+/([^/]+)(?:/|$)", clean)
        if path_match and path_match.group(1).lower() not in {"en-us", "docs", "en"}:
            return False
    return True


def official_tavily_tool(max_results: int = 3) -> TavilySearch:
    """Create a Tavily search tool restricted strictly to official documentation domains."""
    return TavilySearch(max_results=max_results, include_domains=OFFICIAL_DOMAINS)


# ━━━━━━━━━━━━━━━━━  SUFFICIENCY CHECK NODES  ━━━━━━━━━━━━━━━━━

_KB_SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict documentation evidence grader.\n"
     "Split the user question into at most 4 distinct sub-parts. For comparisons or contrasts ('A vs B', "
     "'how do A and B differ', 'combine A with B instead of C'), split into separate focused sub-parts per documented concept "
     "(for example 'when to combine useReducer with useContext' and 'when to use useReducer vs useState') "
     "rather than one combined clause or redundant meta-part.\n"
     "For each part, check ONLY the provided Context and return the 1-based [KB Source N] chunk number and an EXACT verbatim "
     "quote copied character-for-character from that chunk that answers the part, or null if not supported.\n"
     "Reply ONLY with valid JSON matching this schema:\n"
     '{{"parts": [{{"part": "<sub-question>", "chunk": <int or null>, "quote": "<exact substring or null>"}}]}}'),
    ("human", "Question: {q}\n\nContext:\n{ctx}"),
])

_WEB_SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict documentation evidence grader.\n"
     "Evaluate each listed unanswered question part against ONLY the provided [Web Source N] Context.\n"
     "For each part, return the 1-based [Web Source N] chunk number and an EXACT verbatim quote copied character-for-character "
     "from that chunk that answers the part, or null if not supported.\n"
     "Keep the exact same parts in the same order. Reply ONLY with valid JSON:\n"
     '{{"parts": [{{"part": "<exact part>", "chunk": <int or null>, "quote": "<exact substring or null>"}}]}}'),
    ("human", "Parts:\n{parts}\n\nContext:\n{ctx}"),
])

_SUFFICIENCY_ANS = ChatPromptTemplate.from_messages([
    ("system",
     "You are a concise enterprise documentation assistant.\n"
     "• Answer ONLY the Supported Parts strictly from the Verified Context below. Cite every used URL verbatim under **Sources**.\n"
     "• For EVERY item in Unsupported Parts, state literally: \"I couldn't find this in the official docs\".\n"
     "• STRICT CODE & VALUE GROUNDING: NEVER write a fenced code block unless its pattern and arguments appear in Verified Context, and NEVER invent or extrapolate function parameters, keyword arguments, default values, literal numbers, regexes/patterns, or route paths not literally present in Verified Context. If Context names options conceptually without showing a code snippet, state only what Context shows.\n"
     "• Do NOT fill gaps from model memory, do NOT speculate, and write plain prose without 【...】 markers.\n"
     "• Keep answers concise (under 210 words excluding Sources). Use a compact Markdown table ONLY for explicit comparisons."),
    ("human",
     "Question: {q}\n\n"
     "Supported Parts:\n{supported}\n\n"
     "Unsupported Parts:\n{unsupported}\n\n"
     "Verified Context:\n{ctx}\n\n"
     "Reminder: Use ONLY code, arguments, and literal values literally present in Verified Context above."),
])


_PARTIAL_STREAM_ANS = ChatPromptTemplate.from_messages([
    ("system",
     "You are a concise enterprise documentation assistant.\n"
     "• Answer ONLY the Supported Parts listed below using the Verified Context, and cite every used URL verbatim under **Sources**.\n"
     "• Do NOT repeat, summarize, or re-explain anything listed under Already Answered Parts, and do NOT mention or refuse un-checked parts.\n"
     "• STRICT CODE & VALUE GROUNDING: NEVER write a fenced code block unless its pattern and arguments appear in Verified Context, and NEVER invent or extrapolate function parameters, keyword arguments, literal values, route paths, or code snippets not literally present in Verified Context; if no code block appears in Context, state only the documented facts.\n"
     "• Do NOT fill gaps from model memory, write plain prose without 【...】 markers, and stay under 160 words excluding Sources."),
    ("human",
     "Already Answered Parts (do NOT repeat these):\n{already_answered}\n\n"
     "Supported Parts to Answer Now:\n{supported}\n\n"
     "Verified Context:\n{ctx}\n\n"
     "Reminder: Use ONLY code, arguments, and literal values literally present in Verified Context above."),
])


def _format_verified_block(label_prefix: str, chunk_num: int, chunk: dict[str, str]) -> str:
    return f"[{label_prefix} {chunk_num}]\nURL: {chunk['url']}\n{chunk['body']}"


def _grade_parts_against_context(
    raw_llm_output: str,
    ctx: str,
    label_prefix: str,
    expected_parts: list[str],
    allow_split: bool,
) -> tuple[list[dict], list[str], list[str]]:
    """Parse nested grader JSON and verify each quote verbatim in its numbered chunk."""
    parsed = _parse_nested_json(raw_llm_output)
    chunks = _extract_numbered_chunks(ctx, label_prefix)
    items = parsed.get("parts") if isinstance(parsed, dict) else None

    if not isinstance(items, list) or not items:
        return [], list(expected_parts), []

    supported: list[dict] = []
    unanswered: list[str] = []
    blocks: list[str] = []
    seen_blocks: set[tuple[str, int]] = set()

    if allow_split:
        for item in items[:4]:
            if not isinstance(item, dict):
                continue
            part_text = str(item.get("part") or "").strip()
            if not part_text:
                continue
            chunk_raw = item.get("chunk")
            quote = item.get("quote")
            if _verify_quote_in_chunk(quote, chunk_raw, chunks):
                idx = int(chunk_raw)
                supported.append({
                    "part": part_text,
                    "source": f"{label_prefix} {idx}",
                    "url": chunks[idx]["url"],
                    "quote": quote.strip(),
                })
                if (label_prefix, idx) not in seen_blocks:
                    seen_blocks.add((label_prefix, idx))
                    blocks.append(_format_verified_block(label_prefix, idx, chunks[idx]))
            else:
                unanswered.append(part_text)
        if not supported and not unanswered:
            return [], list(expected_parts), []
        return supported, unanswered, blocks

    # Web grading mode: ensure every expected missing part is accounted for
    by_norm_part = {
        _norm_ws(str(it.get("part") or "")).lower(): it
        for it in items
        if isinstance(it, dict) and str(it.get("part") or "").strip()
    }
    for pos, part_text in enumerate(expected_parts):
        item = by_norm_part.get(_norm_ws(part_text).lower())
        if item is None and pos < len(items) and isinstance(items[pos], dict):
            item = items[pos]
        if item and _verify_quote_in_chunk(item.get("quote"), item.get("chunk"), chunks):
            idx = int(item["chunk"])
            supported.append({
                "part": part_text,
                "source": f"{label_prefix} {idx}",
                "url": chunks[idx]["url"],
                "quote": item["quote"].strip(),
            })
            if (label_prefix, idx) not in seen_blocks:
                seen_blocks.add((label_prefix, idx))
                blocks.append(_format_verified_block(label_prefix, idx, chunks[idx]))
        else:
            unanswered.append(part_text)

    return supported, unanswered, blocks


def kb_sufficiency_node(state: PipelineState) -> dict:
    kb_ctx = state.get("kb_context", "")
    q = state["question"]
    deadline = state.get("deep_deadline") or (time.monotonic() + DEEP_PATH_TIMEOUT_S)
    if not kb_ctx.strip():
        return {
            "supported_parts": [],
            "unanswered_parts": [q],
            "timed_out_parts": [],
            "verified_context": "",
            "sufficiency_detail": "KB empty → 0/1 supported",
            "deep_deadline": deadline,
            "route_tier": "deep",
        }

    raw = (_KB_SUFFICIENCY_PROMPT | fast_llm() | StrOutputParser()).invoke({"q": q, "ctx": kb_ctx})

    supported, unanswered, blocks = _grade_parts_against_context(
        raw, kb_ctx, "KB Source", expected_parts=[q], allow_split=True
    )
    total = len(supported) + len(unanswered)
    detail = f"KB sufficiency: {len(supported)}/{total} parts verified"
    return {
        "supported_parts": supported,
        "unanswered_parts": unanswered,
        "timed_out_parts": [],
        "verified_context": "\n\n---\n\n".join(blocks),
        "sufficiency_detail": detail,
        "deep_deadline": deadline,
        "route_tier": "deep",
    }


def _search_single_official_part(tool, part: str) -> tuple[str, list[dict]]:
    try:
        raw = tool.invoke(part)
    except Exception:
        return part, []
    items = raw.get("results", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    return part, items


def official_tavily_search_node(state: PipelineState) -> dict:
    missing = list((state.get("unanswered_parts") or [state["question"]])[:4])
    tool = official_tavily_tool()
    seen_urls: set[str] = set()
    parts: list[str] = []
    idx = 1

    deadline = state.get("deep_deadline")
    remaining = (deadline - time.monotonic()) if deadline else DEEP_PATH_TIMEOUT_S
    if remaining <= 0:
        return {"web_context": "", "timed_out_parts": missing}

    completed_parts: set[str] = set()
    timed_out_parts: list[str] = []
    results_by_part: dict[str, list[dict]] = {}

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(missing)))
    try:
        future_map = {pool.submit(_search_single_official_part, tool, part): part for part in missing}
        try:
            for fut in concurrent.futures.as_completed(future_map, timeout=max(0.05, remaining)):
                part = future_map[fut]
                try:
                    _, items = fut.result()
                except Exception:
                    items = []
                results_by_part[part] = items
                completed_parts.add(part)
        except concurrent.futures.TimeoutError:
            for fut, part in future_map.items():
                if part not in completed_parts:
                    fut.cancel()
                    timed_out_parts.append(part)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    for part in missing:
        for r in results_by_part.get(part, []):
            if not isinstance(r, dict):
                continue
            url = (r.get("url") or "").strip()
            content = (r.get("content") or "").strip()
            if not url or not content or url in seen_urls or not _is_official_url(url):
                continue
            seen_urls.add(url)
            parts.append(f"[Web Source {idx}] Official Web\nURL: {url}\n{_trunc(content, MAX_WEB_CHUNK_CTX)}")
            idx += 1

    web_ctx = _trunc("\n\n---\n\n".join(parts), MAX_KB_CTX) if parts else ""
    return {"web_context": web_ctx, "timed_out_parts": timed_out_parts}


def web_sufficiency_node(state: PipelineState) -> dict:
    missing = list(state.get("unanswered_parts") or [state["question"]])
    timed_out = list(state.get("timed_out_parts") or [])
    web_ctx = state.get("web_context", "")
    prev_supported = list(state.get("supported_parts") or [])
    prev_blocks = [state["verified_context"]] if state.get("verified_context") else []

    deadline = state.get("deep_deadline")
    if deadline and (deadline - time.monotonic()) <= 0 and timed_out and not web_ctx.strip():
        detail = f"{state.get('sufficiency_detail', '')} | Timed out ({len(timed_out)} unverified)"
        return {
            "supported_parts": prev_supported,
            "unanswered_parts": missing,
            "timed_out_parts": timed_out,
            "sufficiency_detail": detail.strip(" |"),
        }

    if not web_ctx.strip():
        suffix = f"Timed out ({len(timed_out)} unverified)" if timed_out else f"Official Web empty → 0/{len(missing)} added"
        detail = f"{state.get('sufficiency_detail', '')} | {suffix}"
        return {
            "supported_parts": prev_supported,
            "unanswered_parts": missing,
            "timed_out_parts": timed_out,
            "sufficiency_detail": detail.strip(" |"),
        }

    if deadline and (deadline - time.monotonic()) <= 0:
        still_timed_out = list(dict.fromkeys(timed_out + missing))
        detail = f"{state.get('sufficiency_detail', '')} | Timed out before web grading ({len(still_timed_out)} unverified)"
        return {
            "supported_parts": prev_supported,
            "unanswered_parts": missing,
            "timed_out_parts": still_timed_out,
            "sufficiency_detail": detail.strip(" |"),
        }

    parts_to_grade = [p for p in missing if p not in timed_out] or missing
    parts_text = "\n".join(f"- {p}" for p in parts_to_grade)
    raw = (_WEB_SUFFICIENCY_PROMPT | fast_llm() | StrOutputParser()).invoke({
        "parts": parts_text,
        "ctx": web_ctx,
    })

    web_sup, still_missing, web_blocks = _grade_parts_against_context(
        raw, web_ctx, "Web Source", expected_parts=parts_to_grade, allow_split=False
    )
    all_unanswered = list(dict.fromkeys(still_missing + [p for p in missing if p in timed_out]))
    all_supported = prev_supported + web_sup
    all_blocks = prev_blocks + web_blocks
    timeout_note = f" (timeout: {len(timed_out)} unverified)" if timed_out else ""
    detail = f"{state.get('sufficiency_detail', '')} | Official Web: +{len(web_sup)}/{len(missing)} verified{timeout_note}"
    return {
        "supported_parts": all_supported,
        "unanswered_parts": all_unanswered,
        "timed_out_parts": timed_out,
        "verified_context": "\n\n---\n\n".join(all_blocks),
        "sufficiency_detail": detail.strip(" |"),
    }


def _format_unanswered_lines(unanswered: list[str], timed_out: set[str]) -> str:
    return "\n".join(
        f"- {p}: timed out — still unverified (I couldn't find this in the official docs within the time limit)"
        if p in timed_out
        else f"- {p}: I couldn't find this in the official docs"
        for p in unanswered
    )


def sufficiency_answer_node(state: PipelineState) -> dict:
    supported = state.get("supported_parts") or []
    unanswered = state.get("unanswered_parts") or []
    timed_out = set(state.get("timed_out_parts") or [])
    verified_ctx = state.get("verified_context", "")

    if not supported:
        if timed_out:
            details = "\n".join(f"- {p}: timed out (still unverified; I couldn't find this in the official docs within the time limit)" for p in unanswered)
            return {
                "answer": f"Deep verification timed out before external docs could be checked.\n\n**Unverified Parts**\n{details}",
                "source": "sufficiency_refusal",
                "route_tier": state.get("route_tier", "deep"),
            }
        return {
            "answer": "I couldn't find this in the official docs.",
            "source": "sufficiency_refusal",
            "route_tier": state.get("route_tier", "deep"),
        }

    sup_lines = "\n".join(
        f"- {p['part']} (supported by {p['source']}, URL: {p['url']})"
        for p in supported
    )
    unsup_lines = "\n".join(f"- {p}" for p in unanswered) if unanswered else "— none —"

    raw = (_SUFFICIENCY_ANS | power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "supported": sup_lines,
        "unsupported": unsup_lines,
        "ctx": verified_ctx,
    })
    ans = _clean_answer(raw, [p["url"] for p in supported])

    if unanswered and ("couldn't find this in the official docs" not in ans.lower() or timed_out):
        refusal_lines = _format_unanswered_lines(unanswered, timed_out)
        ans = f"{ans}\n\n**Unanswered Parts**\n{refusal_lines}"

    used_web = any(p["source"].startswith("Web Source") for p in supported)
    if unanswered:
        src = "kb_and_web" if used_web else "partial_sufficiency"
    else:
        src = "kb_and_web" if used_web else "knowledge_base"
    return {"answer": ans, "source": src, "route_tier": state.get("route_tier", "deep")}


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
