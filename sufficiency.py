"""Sufficiency verification, verbatim quote checking, and official-domain web fallback."""

import concurrent.futures
import json
import re
import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_tavily import TavilySearch

OFFICIAL_DOMAINS = [
    "go.dev",
    "pkg.go.dev",
    "docs.oracle.com",
    "docs.spring.io",
    "fastapi.tiangolo.com",
    "pydantic.dev",
    "docs.pydantic.dev",
    "docs.python.org",
    "peps.python.org",
    "developer.mozilla.org",
    "typescriptlang.org",
    "www.typescriptlang.org",
    "expressjs.com",
    "nodejs.org",
    "postgresql.org",
    "www.postgresql.org",
    "httpwg.org",
    "rfc-editor.org",
    "www.rfc-editor.org",
    "redis.io",
    # Allowed solely for Tavily official fallback when structuring backend-frontend integration answers:
    "react.dev",
]
_OFFICIAL_DOMAIN_SET = frozenset(OFFICIAL_DOMAINS)
_APPROVED_DOC_PREFIXES = (
    "https://github.com/donnemartin/system-design-primer",
)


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
    import main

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
    return main._norm_ws(cleaned)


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


def _is_official_url(url: str) -> bool:
    """Return True only when url belongs to _OFFICIAL_DOMAIN_SET or an exact approved reference URL."""
    clean = (url or "").strip()
    if not clean:
        return False
    if any(clean.startswith(prefix) for prefix in _APPROVED_DOC_PREFIXES):
        return True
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
     "• Keep answers strictly anchored to backend engineering; any frontend integration detail from Tavily may only be used to structure the client boundary of the backend answer.\n"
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
    import main

    parsed = main._parse_nested_json(raw_llm_output)
    chunks = main._extract_numbered_chunks(ctx, label_prefix)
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
            if main._verify_quote_in_chunk(quote, chunk_raw, chunks):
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
        main._norm_ws(str(it.get("part") or "")).lower(): it
        for it in items
        if isinstance(it, dict) and str(it.get("part") or "").strip()
    }
    for pos, part_text in enumerate(expected_parts):
        item = by_norm_part.get(main._norm_ws(part_text).lower())
        if item is None and pos < len(items) and isinstance(items[pos], dict):
            item = items[pos]
        if item and main._verify_quote_in_chunk(item.get("quote"), item.get("chunk"), chunks):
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


def kb_sufficiency_node(state: dict[str, Any]) -> dict:
    import main

    kb_ctx = state.get("kb_context", "")
    q = state["question"]
    deadline = state.get("deep_deadline") or (time.monotonic() + main.DEEP_PATH_TIMEOUT_S)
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

    raw = (_KB_SUFFICIENCY_PROMPT | main.fast_llm() | StrOutputParser()).invoke({"q": q, "ctx": kb_ctx})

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


def official_tavily_search_node(state: dict[str, Any]) -> dict:
    import main

    missing = list((state.get("unanswered_parts") or [state["question"]])[:4])
    tool = main.official_tavily_tool()
    seen_urls: set[str] = set()
    parts: list[str] = []
    idx = 1

    deadline = state.get("deep_deadline")
    remaining = (deadline - time.monotonic()) if deadline else main.DEEP_PATH_TIMEOUT_S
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
            parts.append(f"[Web Source {idx}] Official Web\nURL: {url}\n{main._trunc(content, main.MAX_WEB_CHUNK_CTX)}")
            idx += 1

    web_ctx = main._trunc("\n\n---\n\n".join(parts), main.MAX_KB_CTX) if parts else ""
    return {"web_context": web_ctx, "timed_out_parts": timed_out_parts}


def web_sufficiency_node(state: dict[str, Any]) -> dict:
    import main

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
    raw = (_WEB_SUFFICIENCY_PROMPT | main.fast_llm() | StrOutputParser()).invoke({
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


def sufficiency_answer_node(state: dict[str, Any]) -> dict:
    import main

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

    raw = (_SUFFICIENCY_ANS | main.power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "supported": sup_lines,
        "unsupported": unsup_lines,
        "ctx": verified_ctx,
    })
    ans = main._clean_answer(raw, [p["url"] for p in supported])

    # Strict post-generation grade check: refuse immediately without automated retries if code/values aren't in verified_ctx
    grounded, _ = main._fast_path_answer_grounded(ans, verified_ctx)
    if not grounded:
        return {
            "answer": "I couldn't find this in the official docs.",
            "source": "sufficiency_refusal",
            "route_tier": state.get("route_tier", "deep"),
        }

    if unanswered and ("couldn't find this in the official docs" not in ans.lower() or timed_out):
        refusal_lines = _format_unanswered_lines(unanswered, timed_out)
        ans = f"{ans}\n\n**Unanswered Parts**\n{refusal_lines}"

    used_web = any(p["source"].startswith("Web Source") for p in supported)
    if unanswered:
        src = "kb_and_web" if used_web else "partial_sufficiency"
    else:
        src = "kb_and_web" if used_web else "knowledge_base"
    return {"answer": ans, "source": src, "route_tier": state.get("route_tier", "deep")}
