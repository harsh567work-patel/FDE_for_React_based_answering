"""
Full-Stack Documentation Engine — v2 (Optimized)
=================================================
Two-model architecture  +  deterministic KB scoring  +  source attribution.

Models
------
FAST  → qwen/qwen3.8-27b      guardrail · web eval · query refinement
POWER → openai/gpt-oss-120b   answer generation only
NONE  → KB scoring             deterministic — zero LLM calls
"""

import json
import os
import re
import time
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph

from knowledge_base.vector_store import init_vector_store

load_dotenv()

# ━━━━━━━━━━━━━━━━━━━━━━━  CONFIG  ━━━━━━━━━━━━━━━━━━━━━━━━━━━

FAST_MODEL   = os.getenv("FAST_MODEL",   "qwen/qwen3.8-27b")
POWER_MODEL  = os.getenv("POWER_MODEL",  "openai/gpt-oss-120b")
SUFFICIENCY_CHECK = os.getenv("SUFFICIENCY_CHECK", "false").strip().lower() in {"1", "true", "yes", "on"}

KB_SCORE_THRESHOLD  = 7        # ≥ 7 → answer from KB directly
WEB_SCORE_THRESHOLD = 6        # ≥ 6 → answer from KB + web
KB_TOP_K            = 6        # diverse chunks passed to answer LLM
KB_CANDIDATE_K      = 16       # candidate pool fetched from Qdrant

MAX_KB_CTX    = 5600           # chars sent to answer LLM (preserves all 6 source headers + URLs)
MAX_CHUNK_CTX = 820            # per-chunk body cap so later sources aren't truncated
MAX_WEB_CTX   = 3500
MAX_DEEP_CTX  = 4500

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
    kb_score_detail: str       # human-readable breakdown
    web_context: str           # formatted web results
    web_score: int             # checklist-based 1-10
    web_score_detail: str
    deep_context: str          # deep-research results
    supported_parts: list[dict]
    unanswered_parts: list[str]
    verified_context: str
    sufficiency_detail: str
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


def _extract_json(text: str) -> dict:
    """Robustly extract flat JSON from LLM output."""
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try extracting JSON block
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {}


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


def _verify_quote_in_chunk(
    quote: str | None,
    chunk_num: int | str | None,
    chunks: dict[int, dict[str, str]],
) -> bool:
    """Confirm quote appears verbatim (ignoring whitespace) inside the specified chunk."""
    if not isinstance(quote, str) or chunk_num is None or isinstance(chunk_num, bool):
        return False
    try:
        idx = int(chunk_num)
    except (TypeError, ValueError):
        return False
    if idx not in chunks:
        return False
    norm_quote = _norm_ws(quote)
    if len(norm_quote) < 4:
        return False
    return norm_quote in _norm_ws(chunks[idx]["body"])


# ━━━━━━━━━━━━━━━━━━━━━━━  NODE 1 — GUARDRAIL  ━━━━━━━━━━━━━━

_GUARD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the intake gatekeeper for a specialized developer assistant.\n\n"
     "OUR STRICTLY SUPPORTED TECH STACK (AND NOTHING ELSE):\n"
     "- Frontend: React 19.3 (react.dev), HTML, CSS, JavaScript, TypeScript\n"
     "- Backend & Data: FastAPI 0.168.5, Pydantic 2.14.4, Python 3.15.3, Express 5.3.0, Node.js 26.15.1, PostgreSQL 19.0\n"
     "- Tooling & Protocols: Git 2.98.0 and REST APIs / HTTP\n\n"
     "ANY OTHER LANGUAGE OR TOPIC (Java, C, C++, C#, Go, Rust, PHP, Ruby, Swift, non-tech) IS STRICTLY OUT OF BOUNDS.\n\n"
     "CLASSIFY INTO EXACTLY ONE WORD:\n"
     "- capability: Questions asking what technologies this assistant supports, or asking if it can answer a specific language (e.g. 'can it answer java', 'what do you support?', 'can you answer react?').\n"
     "- relevant: Questions strictly about React, FastAPI, Pydantic, Python, JavaScript, TypeScript, HTML tags (e.g. 'what is a div function', 'how to center a div'), CSS, Express, Node.js, PostgreSQL, REST APIs/HTTP, or Git.\n"
     "- off_topic: ANY question about technologies outside our stack (e.g. Java, C, C++, Go, Rust) OR non-programming topics.\n\n"
     "Reply ONLY with one word: capability, relevant, or off_topic."),
    ("human", "{q}"),
])

_CAPABILITY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DevCopilot, a specialized developer assistant backed by verified official documentation across our full-stack scope.\n\n"
     "RULES:\n"
     "1. Our ONLY supported stack is: React (19.3), FastAPI (0.168.5), Pydantic (2.14.4), Python (3.15.3), JavaScript, TypeScript (6.0), HTML, CSS, Express (5.3.0), Node.js (26.15.1), PostgreSQL (19.0), Git (2.98.0), and REST APIs/HTTP.\n"
     "2. We DO NOT support Java, C, C++, C#, Go, Rust, PHP, Ruby, Kotlin, Swift, or other external ecosystems.\n"
     "3. If the user asks if you support a technology OUTSIDE our stack (e.g. Java), clearly say: 'No, I do not answer questions about [tech]. I am strictly specialized for React, FastAPI, Pydantic, Python, JavaScript, TypeScript, HTML, CSS, Express, Node.js, PostgreSQL, Git, and REST APIs.'\n"
     "4. If the user asks if you support a technology INSIDE our stack (e.g. React, FastAPI, Python, PostgreSQL), clearly say: 'Yes, I support [tech]!' and give 2 quick examples.\n"
     "5. Keep the response under 90 words. Be direct, polite, and concise."),
    ("human", "{q}"),
])


def guardrail_node(state: PipelineState) -> dict:
    q = state["question"].strip()
    q_lower = q.lower()

    # Fast heuristic checks for immediate classification to minimize LLM token overhead
    tech_keywords = [
        "div", "span", "react", "fastapi", "python", "javascript", "typescript",
        "html", "css", "usememo", "usecallback", "useeffect", "usestate", "hook",
        "component", "pydantic", "endpoint", "rest api", "http", "cors", "git",
        "express", "node", "nodejs", "postgresql", "postgres", "sql", "mvcc"
    ]
    unsupported_keywords = [
        "java", "c++", "c#", "golang", "rust", "php", "ruby", "swift", "kotlin", "cobol"
    ]

    try:
        category = (_GUARD_PROMPT | fast_llm() | StrOutputParser()).invoke(
            {"q": q}
        ).strip().lower()
    except Exception:
        if any(term in q_lower for term in ["can you", "can it", "do you support", "what stack", "what languages", "what can you"]):
            category = "capability"
        elif any(_contains_term(q_lower, u) for u in unsupported_keywords):
            category = "off_topic"
        elif any(_contains_term(q_lower, w) for w in tech_keywords):
            category = "relevant"
        else:
            category = "off_topic"

    if "capability" in category:
        try:
            ans = (_CAPABILITY_PROMPT | fast_llm() | StrOutputParser()).invoke({"q": q})
        except Exception:
            ans = (
                "I am strictly specialized for full-stack web engineering: **React**, **FastAPI**, **Pydantic**, "
                "**Python**, **JavaScript**, **TypeScript**, **HTML/CSS**, **Express**, **Node.js**, "
                "**PostgreSQL**, **Git**, and **REST APIs**. "
                "I do not answer questions about external ecosystems like Java, C++, or Go."
            )
        return {
            "is_relevant": False,
            "answer": ans,
            "source": "capability",
        }

    if "relevant" in category:
        return {"is_relevant": True}

    return {
        "is_relevant": False,
        "answer": (
            "⛔ This question is outside my supported tech stack. I do not answer questions about external or non-supported topics. "
            "My scope is strictly limited to official full-stack web documentation: **React**, **FastAPI**, **Pydantic**, "
            "**Python**, **JavaScript**, **TypeScript**, **HTML/CSS**, **Express**, **Node.js**, **PostgreSQL**, **Git**, and **REST APIs**."
        ),
        "source": "guardrail",
    }


# ━━━━━━━━━━━━━━━━━━━━━  NODE 2 — KB SEARCH  ━━━━━━━━━━━━━━━━

def kb_search_node(state: PipelineState) -> dict:
    results = vs().similarity_search_with_score(state["question"], k=KB_CANDIDATE_K)

    if not results:
        return {"kb_context": "", "kb_score": 0, "kb_score_detail": "No chunks found"}

    q_tokens = _tokenize(state["question"]) or set(re.findall(r"[a-z0-9_]+", state["question"].lower()))
    scored = []

    for doc, sim in results:
        d_tokens = set(re.findall(r"[a-z0-9_]+", doc.page_content.lower()))
        kw = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
        density = min(len(doc.page_content) / 500, 1.0)
        comp = sim * 0.65 + kw * 0.20 + density * 0.15
        scored.append({
            "doc": doc,
            "tokens": d_tokens,
            "base_url": doc.metadata.get("url", "").split("#")[0],
            "sim": round(sim, 4),
            "kw": round(kw, 4),
            "density": round(density, 2),
            "composite": round(comp, 4),
        })

    scored.sort(key=lambda x: x["composite"], reverse=True)

    # Diversity + multi-entity selection: cap at 2 chunks per base URL when possible
    # and reward covering query tokens not yet represented in selected chunks.
    selected: list[dict] = []
    remaining = list(scored)
    covered_tokens: set[str] = set()
    url_counts: dict[str, int] = {}

    while remaining and len(selected) < KB_TOP_K:
        eligible = [c for c in remaining if not c["base_url"] or url_counts.get(c["base_url"], 0) < 2]
        pool = eligible if eligible else remaining
        uncovered = q_tokens - covered_tokens

        def _rank_key(c: dict) -> float:
            if not uncovered:
                return c["composite"]
            new_hits = len(uncovered & c["tokens"]) / len(q_tokens)
            return c["composite"] + 0.15 * new_hits

        best = max(pool, key=_rank_key)
        selected.append(best)
        remaining.remove(best)
        covered_tokens |= best["tokens"]
        if best["base_url"]:
            url_counts[best["base_url"]] = url_counts.get(best["base_url"], 0) + 1

    # final score from top-3 scored composites → 1-10
    top3 = scored[:3]
    avg = sum(s["composite"] for s in top3) / len(top3)
    final = max(1, min(10, round(avg * 12)))

    # detail string
    detail_lines = [f"avg_composite={avg:.3f} → score={final}/10"]
    for i, s in enumerate(top3, 1):
        meta = s["doc"].metadata
        tech_label = f"{meta.get('technology', '')} {meta.get('version', '')}".strip()
        detail_lines.append(
            f"  #{i}  sim={s['sim']}  kw={s['kw']}  den={s['density']}  "
            f"comp={s['composite']}  [{tech_label}]"
        )
    detail = "\n".join(detail_lines)

    # build context with official source attribution and per-chunk body budget
    parts = []
    for i, s in enumerate(selected, 1):
        d = s["doc"]
        tech = d.metadata.get("technology", "?")
        version = d.metadata.get("version", "")
        section = d.metadata.get("section") or d.metadata.get("path", "")
        tier = d.metadata.get("tier", "")
        url = d.metadata.get("url", "")
        ver_str = f" v{version}" if version else ""
        tier_str = f" (Tier {tier})" if tier else ""
        parts.append(
            f"[KB Source {i}] {tech}{ver_str} — {section}{tier_str}  (relevance: {s['composite']})\n"
            f"URL: {url}\n"
            f"{_trunc(d.page_content, MAX_CHUNK_CTX)}"
        )

    return {
        "kb_context": _trunc("\n\n---\n\n".join(parts), MAX_KB_CTX),
        "kb_score": final,
        "kb_score_detail": detail,
    }


# ━━━━━━━━━━━━━━━━━━━  NODE 3 — KB DIRECT ANSWER  ━━━━━━━━━━━

_BASE_ANS_RULES = (
    "You are a concise enterprise documentation assistant backed by verified official documentation across our full-stack scope "
    "(React 19.3, FastAPI 0.168.5, Pydantic 2.14.4, Python 3.15.3, JavaScript, TypeScript 6.0, HTML, CSS, Express 5.3.0, Node.js 26.15.1, PostgreSQL 19.0, Git 2.98.0, and REST APIs/HTTP).\n"
    "• Focus strictly on this supported full-stack scope. Do NOT discuss unrelated languages (e.g. C, C++, R, Java, Go, Rust).\n"
    "• Ground EVERY statement, parameter name, and code example strictly in the provided Context. "
    "If any part of the question is missing from the Context—including an unstated internal 'why' mechanism or parameter name not shown in Context—explicitly write 'Not found in the retrieved sources.' for that part and NEVER invent it from memory.\n"
    "• Keep the answer body concise and under 210 words (excluding the Sources section).\n"
    "• When asked about 'div' or 'div function', clarify that <div> is an HTML/React built-in layout element, not a mathematical function.\n"
    "• COMPARISON QUERIES ONLY: Only when the user explicitly asks to compare, differentiate, or contrast items (e.g. 'difference', 'vs', 'differentiate', 'compare'), include a compact 3–4 row Markdown table (every row starting and ending with '|'). Do NOT output tables for how-to, single-topic, or debugging questions.\n"
    "• CITATIONS: Write plain prose without 【...】 markers. Always end with a '**Sources**' bullet list citing EVERY source you used with its exact https:// URL copied verbatim from the Context headers.\n"
    "• Do NOT fabricate information."
)

_KB_ANS = ChatPromptTemplate.from_messages([
    ("system", _BASE_ANS_RULES),
    ("human", "Q: {q}\n\nContext:\n{ctx}"),
])


def _extract_context_urls(ctx: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"(?m)^URL:\s*(https?://\S+)", ctx)))


def kb_answer_node(state: PipelineState) -> dict:
    ctx = state["kb_context"]
    raw = (_KB_ANS | power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "ctx": ctx,
    })
    return {"answer": _clean_answer(raw, _extract_context_urls(ctx)), "source": "knowledge_base"}


# ━━━━━━━━━━━━━━━━━━  NODE 4 — TAVILY WEB SEARCH  ━━━━━━━━━━━

def _fmt_tavily(raw) -> str:
    if isinstance(raw, dict):
        if raw.get("error"):
            return f"Search error: {raw['error']}"
        items = raw.get("results", [])
    elif isinstance(raw, list):
        items = raw
    else:
        return str(raw)

    parts = []
    for r in items:
        if isinstance(r, dict):
            parts.append(f"[Web] {r.get('url', '')}\n{r.get('content', '')}")
        else:
            parts.append(str(r))
    return "\n\n".join(parts) if parts else "No search results found."


def official_tavily_tool() -> TavilySearch:
    """Create a Tavily search tool restricted strictly to official documentation domains."""
    return TavilySearch(max_results=3, include_domains=OFFICIAL_DOMAINS)


def tavily_search_node(state: PipelineState) -> dict:
    try:
        raw = TavilySearch(max_results=5).invoke(state["question"])
        txt = _fmt_tavily(raw)
    except Exception as e:
        txt = f"Search error: {e}"
    return {"web_context": _trunc(txt, MAX_WEB_CTX)}


# ━━━━━━━━━━━━━━━  NODE 5 — WEB EVAL (CHECKLIST)  ━━━━━━━━━━━

_WEB_EVAL = ChatPromptTemplate.from_messages([
    ("system",
     "Evaluate if these search results can answer the question.\n"
     "Reply with ONLY valid JSON — no other text:\n"
     '{{"addresses_question": true/false, "has_specifics": true/false, '
     '"authoritative": true/false, "sufficient": true/false}}'),
    ("human", "Question: {q}\n\nResults:\n{ctx}"),
])


def web_evaluate_node(state: PipelineState) -> dict:
    raw = (_WEB_EVAL | fast_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "ctx": state.get("web_context", ""),
    })
    criteria = _extract_json(raw)
    true_count = sum(1 for v in criteria.values() if v is True)
    score = max(1, round(true_count * 2.5))

    detail = " | ".join(f"{k}={'✓' if v else '✗'}" for k, v in criteria.items())
    detail += f" → {true_count}/4 → score={score}/10"

    return {"web_score": score, "web_score_detail": detail}


# ━━━━━━━━━━━━━━━  NODE 6 — WEB-AUGMENTED ANSWER  ━━━━━━━━━━━

_WEB_ANS = ChatPromptTemplate.from_messages([
    ("system", _BASE_ANS_RULES),
    ("human", "Q: {q}\n\nKB Context:\n{kb}\n\nWeb Context:\n{web}"),
])


def web_answer_node(state: PipelineState) -> dict:
    kb = state.get("kb_context", "— none —")
    web = state.get("web_context", "— none —")
    raw = (_WEB_ANS | power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "kb": kb,
        "web": web,
    })
    return {"answer": _clean_answer(raw, _extract_context_urls(kb)), "source": "kb_and_web"}


# ━━━━━━━━━━━━━━━━  NODE 7 — DEEP RESEARCH  ━━━━━━━━━━━━━━━━━

_REFINE = ChatPromptTemplate.from_messages([
    ("system", "Rewrite into a precise technical search query focusing strictly on our supported full-stack web technologies. Reply with ONLY the query."),
    ("human", "{q}"),
])


def deep_research_node(state: PipelineState) -> dict:
    refined = (_REFINE | fast_llm() | StrOutputParser()).invoke(
        {"q": state["question"]}
    ).strip()

    try:
        raw = TavilySearch(max_results=5).invoke(refined)
        txt = _fmt_tavily(raw)
    except Exception as e:
        txt = f"Deep search error: {e}"

    return {"deep_context": _trunc(txt, MAX_DEEP_CTX)}


# ━━━━━━━━━━━━━━━━━━  NODE 8 — FINAL ANSWER  ━━━━━━━━━━━━━━━━

_FINAL_ANS = ChatPromptTemplate.from_messages([
    ("system", _BASE_ANS_RULES),
    ("human", "Q: {q}\n\nAll Context:\n{ctx}"),
])


def final_answer_node(state: PipelineState) -> dict:
    # Reserve explicit budgets so full KB/Web contexts never crowd out deep_context
    budget_map = [
        ("KB Context", state.get("kb_context"), 1150),
        ("Web Context", state.get("web_context"), 1150),
        ("Deep Research", state.get("deep_context"), 2050),
    ]
    sections = [
        f"### {label}\n{_trunc(content, limit)}"
        for label, content, limit in budget_map
        if content
    ]

    ctx = "\n\n---\n\n".join(sections) or "No context found."

    raw = (_FINAL_ANS | power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "ctx": _trunc(ctx, MAX_DEEP_CTX),
    })
    return {"answer": _clean_answer(raw, _extract_context_urls(ctx)), "source": "deep_research"}


# ━━━━━━━━━━━━━━━━━━━━━  ROUTING  ━━━━━━━━━━━━━━━━━━━━━━━━━━━

def route_guardrail(state: PipelineState) -> str:
    return "kb_search" if state.get("is_relevant") else END


def route_kb(state: PipelineState) -> str:
    return "kb_answer" if state.get("kb_score", 0) >= KB_SCORE_THRESHOLD else "tavily_search"


def route_web(state: PipelineState) -> str:
    return "web_answer" if state.get("web_score", 0) >= WEB_SCORE_THRESHOLD else "deep_research"


# ━━━━━━━━━━━━━━━━━━━  GRAPH ASSEMBLY  ━━━━━━━━━━━━━━━━━━━━━━

def build_pipeline():
    g = StateGraph(PipelineState)

    g.add_node("guardrail",     guardrail_node)
    g.add_node("kb_search",     kb_search_node)
    g.add_node("kb_answer",     kb_answer_node)
    g.add_node("tavily_search", tavily_search_node)
    g.add_node("web_evaluate",  web_evaluate_node)
    g.add_node("web_answer",    web_answer_node)
    g.add_node("deep_research", deep_research_node)
    g.add_node("final_answer",  final_answer_node)

    g.set_entry_point("guardrail")

    g.add_conditional_edges("guardrail", route_guardrail,
                            {"kb_search": "kb_search", END: END})

    g.add_conditional_edges("kb_search", route_kb,
                            {"kb_answer": "kb_answer", "tavily_search": "tavily_search"})

    g.add_edge("kb_answer", END)

    g.add_edge("tavily_search", "web_evaluate")

    g.add_conditional_edges("web_evaluate", route_web,
                            {"web_answer": "web_answer", "deep_research": "deep_research"})

    g.add_edge("web_answer", END)
    g.add_edge("deep_research", "final_answer")
    g.add_edge("final_answer", END)

    return g.compile()


# ━━━━━━━━━━━━━━━━━━━━━━━  CLI  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_LABELS = {
    "guardrail":      "⛔ Guardrail",
    "knowledge_base": "📚 Knowledge Base",
    "kb_and_web":     "📚 KB + 🌐 Web",
    "deep_research":  "🔬 Deep Research",
}


def main():
    print("=" * 60)
    print("  Full-Stack Documentation Engine  v2")
    print(f"  Fast: {FAST_MODEL}  |  Power: {POWER_MODEL}")
    print("=" * 60)
    print("Type 'quit' to stop.\n")

    pipeline = build_pipeline()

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
        result = pipeline.invoke({"question": q})
        elapsed = time.time() - t0

        src = result.get("source", "?")
        print(f"\n  Route     : {_LABELS.get(src, src)}")
        print(f"  Time      : {elapsed:.1f}s")

        if result.get("kb_score"):
            print(f"  KB Score  : {result['kb_score']}/10  "
                  f"{'✅ Strong' if result['kb_score'] >= KB_SCORE_THRESHOLD else '→ Fallback'}")
        if result.get("kb_score_detail"):
            for line in result["kb_score_detail"].split("\n"):
                print(f"    {line}")

        if result.get("web_score"):
            print(f"  Web Score : {result['web_score']}/10  "
                  f"{'✅ Good' if result['web_score'] >= WEB_SCORE_THRESHOLD else '→ Deep Research'}")
        if result.get("web_score_detail"):
            print(f"    {result['web_score_detail']}")

        print("─" * 60)
        print(result.get("answer", "No answer generated."))
        print("─" * 60)


if __name__ == "__main__":
    main()
