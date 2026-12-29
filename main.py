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

from knowledge_base.vector_store import init_vector_store

load_dotenv()

# ━━━━━━━━━━━━━━━━━━━━━━━  CONFIG  ━━━━━━━━━━━━━━━━━━━━━━━━━━━

FAST_MODEL   = os.getenv("FAST_MODEL",   "qwen/qwen3.8-27b")
POWER_MODEL  = os.getenv("POWER_MODEL",  "openai/gpt-oss-120b")
SUFFICIENCY_CHECK = os.getenv("SUFFICIENCY_CHECK", "false").strip().lower() in {"1", "true", "yes", "on"}
FAST_PATH_ROUTING = os.getenv("FAST_PATH_ROUTING", "true").strip().lower() in {"1", "true", "yes", "on"}
ENABLE_ANSWER_CACHE = os.getenv("ENABLE_ANSWER_CACHE", "true").strip().lower() in {"1", "true", "yes", "on"}
DEEP_PATH_TIMEOUT_S = float(os.getenv("DEEP_PATH_TIMEOUT_S", "15.0"))

KB_SCORE_THRESHOLD  = 7        # ≥ 7 → strong KB score
MIN_FAST_KW         = float(os.getenv("MIN_FAST_KW", "0.50"))  # lexical guard against single-keyword traps
WEB_SCORE_THRESHOLD = 6        # ≥ 6 → answer from KB + web
KB_TOP_K            = 6        # diverse chunks passed to answer LLM
KB_CANDIDATE_K      = 16       # candidate pool fetched from Qdrant

MAX_KB_CTX        = 5600           # chars sent to answer LLM (preserves all 6 source headers + URLs)
MAX_CHUNK_CTX     = 820            # per-chunk body cap so later sources aren't truncated
MAX_WEB_CHUNK_CTX = 1400           # per-web-snippet cap so intro headers don't clip key sentences
MAX_WEB_CTX       = 3500
MAX_DEEP_CTX      = 4500

PINNED_VERSIONS: dict[str, str] = {
    "react": "19.3",
    "fastapi": "0.168.5",
    "pydantic": "2.14.4",
    "python": "3.15.3",
    "typescript": "6.0",
    "express": "5.3.0",
    "nodejs": "26.15.1",
    "postgresql": "19.0",
    "git": "2.98.0",
    "javascript": "es2026",
    "html": "living",
    "css": "living",
    "rest": "rfc9110",
}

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
    web_context: str           # formatted web results
    web_score: int             # checklist-based 1-10
    web_score_detail: str
    deep_context: str          # deep-research results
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


# ━━━━━━━━━━━━━━  FAST/DEEP ROUTING + LANG/VERSION CACHE  ━━━━

_TECH_SIGNATURES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("react", ("react", "usememo", "usecallback", "useeffect", "usestate", "useref", "usereducer", "usecontext", "useactionstate", "useformstatus", "jsx", "tsx", "suspense", "fibernode")),
    ("fastapi", ("fastapi", "apirouter", "depends", "httpexception", "backgroundtasks", "streamingresponse", "lifespan", "starlette", "uvicorn")),
    ("pydantic", ("pydantic", "basemodel", "field_validator", "model_validator", "typeadapter")),
    ("python", ("python", "asyncio", "taskgroup", "asynccontextmanager", "cpython", "pytest", "pip")),
    ("typescript", ("typescript", "tsconfig", "interface", "keyof")),
    ("javascript", ("javascript", "ecmascript", "promise", "closure")),
    ("express", ("express", "expressjs", "router")),
    ("nodejs", ("node.js", "nodejs", "node", "npm")),
    ("postgresql", ("postgresql", "postgres", "psql", "mvcc", "btree", "gin")),
    ("git", ("git", "rebase", "cherry-pick", "worktree")),
    ("html", ("html", "div", "span")),
    ("css", ("css", "flexbox", "grid")),
    ("rest", ("rest api", "http", "cors", "status code")),
)

_MULTIPART_RE = re.compile(
    r"\b(?:compare|differentiate|difference\s+between|vs\.?|versus|both|respectively)\b"
    r"|\b(?:and\s+(?:how|what|why|when|where|which|does|do|can|is|are|should|what's)|also|in\s+addition|plus)\b",
    re.IGNORECASE,
)

# Cache bucketed strictly by (language_key, version_key) -> list of entries
_ANSWER_CACHE: dict[tuple[str, str], list[dict]] = {}


def clear_answer_cache() -> None:
    """Clear the in-memory verified answer cache."""
    _ANSWER_CACHE.clear()


def _detect_technologies(question: str) -> list[str]:
    ql = question.lower()
    hits = [tech for tech, kws in _TECH_SIGNATURES if any(_contains_term(ql, kw) for kw in kws)]
    return hits


def _detect_lang_and_version(question: str, kb_context: str = "") -> tuple[str, str]:
    """Infer canonical (language, version) key so stale versions/other languages never collide."""
    ql = question.lower()
    techs = _detect_technologies(question)
    if not techs and kb_context:
        kl = kb_context.lower()
        techs = [t for t in PINNED_VERSIONS if _contains_term(kl, t)]
    lang_key = "+".join(sorted(dict.fromkeys(techs))) if techs else "general"

    # Extract explicit version from question (e.g. "React 18", "Python 3.12", "Pydantic v1", "Express 5")
    ver_matches = re.findall(
        r"\b(?:react|fastapi|pydantic|python|typescript|express|node(?:\.js|js)?|postgres(?:ql)?|git)\s+v?(\d+(?:\.\d+){0,2})\b",
        ql,
    )
    if not ver_matches:
        ver_matches = re.findall(r"\bv(\d+(?:\.\d+){1,2})\b", ql)
    if ver_matches:
        version_key = "+".join(ver_matches)
    elif techs:
        version_key = "+".join(PINNED_VERSIONS.get(t, "latest") for t in sorted(dict.fromkeys(techs)))
    else:
        version_key = "latest"
    return lang_key, version_key


def _cache_norm_question(question: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", question.lower()).split())


def lookup_cached_answer(question: str, exact_only: bool = False) -> dict | None:
    """Return a cached verified result for exact normalized matches (or close matches if exact_only=False)."""
    if not ENABLE_ANSWER_CACHE:
        return None
    bucket_key = _detect_lang_and_version(question)
    entries = _ANSWER_CACHE.get(bucket_key)
    if not entries:
        return None

    norm_q = _cache_norm_question(question)
    for entry in entries:
        if entry["norm_q"] == norm_q:
            return {**entry["result"], "cache_hit": True, "route_tier": "cache"}

    if exact_only:
        return None

    q_tokens = _tokenize(question) or set(norm_q.split())
    best_entry = None
    best_sim = 0.0

    for entry in entries:
        if not q_tokens or not entry["tokens"]:
            continue
        union = q_tokens | entry["tokens"]
        sim = len(q_tokens & entry["tokens"]) / len(union) if union else 0.0
        if sim >= 0.85 and sim > best_sim:
            best_sim = sim
            best_entry = entry

    if best_entry is not None:
        return {**best_entry["result"], "cache_hit": True, "route_tier": "cache"}
    return None


def store_cached_answer(question: str, result: dict) -> None:
    """Cache only completely verified, non-error answers keyed by (language, version)."""
    if not ENABLE_ANSWER_CACHE:
        return
    src = result.get("source", "")
    ans = (result.get("answer") or "").strip()
    if not ans or src in {"error", "guardrail", "capability", "sufficiency_refusal", "partial_sufficiency"}:
        return
    if result.get("unanswered_parts") or result.get("timed_out_parts"):
        return

    bucket_key = _detect_lang_and_version(question, result.get("kb_context", ""))
    norm_q = _cache_norm_question(question)
    tokens = _tokenize(question) or set(norm_q.split())
    bucket = _ANSWER_CACHE.setdefault(bucket_key, [])
    for existing in bucket:
        if existing["norm_q"] == norm_q:
            existing["result"] = dict(result)
            return
    bucket.append({"norm_q": norm_q, "tokens": tokens, "result": dict(result)})


def _is_multi_part_question(question: str) -> bool:
    """Simple deterministic rules for detecting compound or multi-part questions."""
    q = question.strip()
    if q.count("?") > 1:
        return True
    if ";" in q and len([c for c in q.split(";") if c.strip()]) > 1:
        return True
    if _MULTIPART_RE.search(q):
        return True
    # Only count distinct non-overlapping ecosystem groups so "Python asyncio" or "React JSX" stays single-topic
    techs = set(_detect_technologies(q))
    if "python" in techs and ("fastapi" in techs or "pydantic" in techs):
        techs.discard("python")
    if "javascript" in techs and ("react" in techs or "nodejs" in techs or "express" in techs):
        techs.discard("javascript")
    if "nodejs" in techs and "express" in techs:
        techs.discard("nodejs")
    if len(techs) > 1:
        return True
    return len(q.split()) > 22


def _should_use_fast_path(state: PipelineState) -> bool:
    """Use fast path when retrieval is strong/well-matched and question is single-part."""
    if not FAST_PATH_ROUTING:
        return False
    if state.get("kb_score", 0) < KB_SCORE_THRESHOLD:
        return False
    if state.get("kb_top_kw", 0.0) < MIN_FAST_KW:
        return False
    return not _is_multi_part_question(state["question"])


# ━━━━━━━━━━━━━━━━━━━━━━━  NODE 1 — GUARDRAIL  ━━━━━━━━━━━━━━

_GUARD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the intake gatekeeper for a specialized developer assistant.\n\n"
     "OUR STRICTLY SUPPORTED TECH STACK (AND NOTHING ELSE):\n"
     "- Frontend: React 19.3 (react.dev), HTML, CSS, JavaScript, TypeScript\n"
     "- Backend & Data: FastAPI 0.168.5, Pydantic 2.14.4, Python 3.15.3, Express 5.3.0, Node.js 26.15.1, PostgreSQL 19.0\n"
     "- Tooling & Protocols: Git 2.98.0 and REST APIs / HTTP\n\n"
     "ANY OTHER LANGUAGE OR TOPIC (Java, C, C++, C#, Go, Rust, PHP, Ruby, Swift, non-tech, gaming) IS STRICTLY OUT OF BOUNDS.\n\n"
     "CLASSIFY INTO EXACTLY ONE WORD:\n"
     "- capability: Questions asking what technologies this assistant supports, or asking if it can answer a specific language (e.g. 'can it answer java', 'what do you support?', 'can you answer react?').\n"
     "- relevant: Clear developer questions clearly linked to React, FastAPI, Pydantic, Python, JavaScript, TypeScript, HTML tags (e.g. 'what is a div function', 'how to center a div'), CSS, Express, Node.js, PostgreSQL, REST APIs/HTTP, or Git.\n"
     "- clarify: Vague, underspecified, or ambiguous queries with no clear link to our supported stack (e.g. 'Tell how can i work round myself with controllers', 'how do I fix it?', 'my controller isn't working').\n"
     "- off_topic: ANY question clearly about technologies outside our stack (e.g. Java, C, C++, Go, Rust) OR non-programming topics.\n\n"
     "Reply ONLY with one word: capability, relevant, clarify, or off_topic."),
    ("human", "{q}"),
])

_CLARIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DevCopilot, a specialized developer assistant for: React, FastAPI, Pydantic, Python, JavaScript, "
     "TypeScript, HTML, CSS, Express, Node.js, PostgreSQL, Git, and REST APIs.\n"
     "The user asked a vague or ambiguous question with no clear link to our supported stack.\n"
     "Ask ONE concise clarifying question (under 65 words) offering 2-3 concrete interpretations within our supported stack "
     "(for example Express/FastAPI route controllers or React controlled components if they said 'controllers'). Do NOT answer off-topic things like gaming hardware."),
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
        "html", "css", "usememo", "usecallback", "useeffect", "usestate", "useactionstate",
        "useformstatus", "useref", "usereducer", "usecontext", "suspense", "lazy", "hook", "hooks",
        "component", "components", "jsx", "tsx", "pydantic", "basemodel", "endpoint", "endpoints",
        "depends", "apirouter", "router", "routers", "httpexception", "backgroundtasks",
        "streamingresponse", "lifespan", "asynccontextmanager", "rest api", "rest", "http", "cors",
        "middleware", "git", "rebase", "cherry-pick", "worktree", "express", "node", "nodejs",
        "postgresql", "postgres", "sql", "mvcc", "btree", "gin", "primary key", "foreign key",
        "asyncio", "taskgroup", "closure", "closures", "promise", "promises", "async", "await",
        "flexbox", "grid", "memoization", "strictmode", "validator", "validators", "validation",
        "json schema", "model_validate", "status code",
    ]
    unsupported_keywords = [
        "java", "c++", "c#", "golang", "rust", "php", "ruby", "swift", "kotlin", "cobol"
    ]
    ambiguous_vague_keywords = [
        "controller", "controllers", "gamepad", "joystick", "console", "steam",
    ]

    # Fast deterministic gate BEFORE LLM call to avoid paying model latency on clear queries
    has_capability_phrase = any(
        term in q_lower for term in ["can you", "can it", "do you support", "what stack", "what languages", "what can you"]
    )
    has_unsupported = any(_contains_term(q_lower, u) for u in unsupported_keywords)
    has_supported = any(_contains_term(q_lower, w) for w in tech_keywords)
    has_ambiguous_no_stack = (not has_supported) and any(
        _contains_term(q_lower, a) for a in ambiguous_vague_keywords
    )

    if has_supported and not has_capability_phrase and not has_unsupported:
        category = "relevant"
    elif has_unsupported and not has_capability_phrase and not has_supported:
        category = "off_topic"
    elif has_ambiguous_no_stack and not has_capability_phrase:
        category = "clarify"
    else:
        try:
            category = (_GUARD_PROMPT | fast_llm() | StrOutputParser()).invoke(
                {"q": q}
            ).strip().lower()
        except Exception:
            if has_capability_phrase:
                category = "capability"
            elif has_unsupported:
                category = "off_topic"
            elif has_supported:
                category = "relevant"
            else:
                category = "clarify"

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

    if "clarify" in category or ("relevant" not in category and "off_topic" not in category):
        try:
            ans = (_CLARIFY_PROMPT | fast_llm() | StrOutputParser()).invoke({"q": q})
        except Exception:
            ans = (
                "Your question doesn't clearly specify which technology from our supported stack you're working with. "
                "Could you clarify what you'd like to build or debug—for example, **Express/FastAPI route handlers or controllers**, "
                "**React controlled form inputs**, or another topic in **Python / JavaScript / TypeScript / PostgreSQL / Git**?"
            )
        return {
            "is_relevant": False,
            "answer": ans,
            "source": "clarification",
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
        return {"kb_context": "", "kb_score": 0, "kb_top_kw": 0.0, "kb_score_detail": "No chunks found"}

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
        "kb_top_kw": max((s["kw"] for s in top3), default=0.0),
        "kb_score_detail": detail,
    }


# ━━━━━━━━━━━━━━━━━━━  NODE 3 — KB DIRECT ANSWER  ━━━━━━━━━━━

_BASE_ANS_RULES = (
    "You are a concise enterprise documentation assistant backed by verified official documentation across our full-stack scope "
    "(React 19.3, FastAPI 0.168.5, Pydantic 2.14.4, Python 3.15.3, JavaScript, TypeScript 6.0, HTML, CSS, Express 5.3.0, Node.js 26.15.1, PostgreSQL 19.0, Git 2.98.0, and REST APIs/HTTP).\n"
    "• Focus strictly on this supported full-stack scope. Do NOT discuss unrelated languages (e.g. C, C++, R, Java, Go, Rust).\n"
    "• Ground EVERY statement, symbol, parameter name, keyword argument, default value, regex/pattern, route path, and code example strictly in the provided Context. "
    "NO UNRETRIEVED CODE BLOCKS OR ARGUMENTS: Do NOT write a fenced code block unless that code block and its exact arguments appear in Context, and NEVER invent or extrapolate parameter names, keyword arguments, literal numbers, regexes, or route paths not literally present in Context (when Context describes options only conceptually without code, reply in prose using ONLY the terms shown in Context). "
    "If any part of the question is missing from the Context—including an unstated internal 'why' mechanism or parameter name not shown in Context—explicitly write 'Not found in the retrieved sources.' for that part and NEVER invent it from memory.\n"
    "• Keep the answer body concise and under 210 words (excluding the Sources section).\n"
    "• When asked about 'div' or 'div function', clarify that <div> is an HTML/React built-in layout element, not a mathematical function.\n"
    "• COMPARISON QUERIES ONLY: Only when the user explicitly asks to compare, differentiate, or contrast items (e.g. 'difference', 'vs', 'differentiate', 'compare'), include a compact 3–4 row Markdown table (every row starting and ending with '|'). Do NOT output tables for how-to, single-topic, or debugging questions.\n"
    "• CITATIONS: Write plain prose without 【...】 markers. Always end with a '**Sources**' bullet list citing EVERY source you used with its exact https:// URL copied verbatim from the Context headers.\n"
    "• Do NOT fabricate information."
)

_KB_ANS = ChatPromptTemplate.from_messages([
    ("system", _BASE_ANS_RULES),
    ("human",
     "Q: {q}\n\nContext:\n{ctx}\n\n"
     "Reminder: Cite ONLY facts, code, arguments, and values literally present in Context above; "
     "do NOT write a code block or example arguments that are not shown in Context."),
])


def _extract_context_urls(ctx: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"(?m)^URL:\s*(https?://\S+)", ctx)))


_GROUNDING_BUILTIN_IGNORE = frozenset({
    "app", "def", "async", "await", "return", "import", "from", "class", "for", "in",
    "if", "else", "elif", "try", "except", "finally", "with", "as", "pass", "break",
    "continue", "raise", "true", "false", "none", "null", "const", "let", "var",
    "function", "export", "default", "str", "int", "float", "bool", "list", "dict",
    "set", "tuple", "any", "void", "div", "span", "http", "https", "json", "api",
    "url", "rest", "html", "css", "jsx", "tsx", "prev", "value", "state", "setstate",
    "name", "id", "item", "items", "data", "error", "err", "req", "res", "next",
    "self", "cls", "key", "keys", "index", "count", "setcount", "component", "props",
    "children", "string", "number", "foo", "bar",
})


def _fast_path_answer_grounded(answer: str, kb_context: str) -> tuple[bool, list[str]]:
    """Verify code identifiers, parameters, and literal values in a fast-path answer appear in kb_context."""
    body = re.split(r"(?im)^(?:#{1,4}\s*|\*{2})?sources?(?:\*{2})?:?", answer, maxsplit=1)[0]
    ctx_lower = _norm_ws(kb_context).lower()
    ctx_compact = re.sub(r"\s+", "", ctx_lower)
    missing: list[str] = []

    fenced = re.findall(r"```[a-zA-Z0-9_-]*\n([\s\S]*?)```", body)
    inline = [
        s for s in re.findall(r"`([^`\n]+)`", body) if not s.startswith(("http://", "https://"))
    ]
    for seg in fenced + inline:
        # Check keyword arguments (param=val)
        for param, val in re.findall(
            r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^,\s)\]}]+)", seg
        ):
            if param.lower() not in _GROUNDING_BUILTIN_IGNORE and param.lower() not in ctx_lower:
                missing.append(f"param:{param}")
            val_clean = val.strip("\"'")
            if (
                len(val_clean) >= 2
                and val_clean.lower() not in _GROUNDING_BUILTIN_IGNORE
                and re.search(r"[0-9a-zA-Z]", val_clean)
                and val_clean.lower() not in ctx_compact
            ):
                missing.append(f"val:{val_clean}")

        # Check route path strings inside code (e.g. "/users/{username}")
        for route in re.findall(r'["\'](/[^"\'\s]{2,})["\']', seg):
            if route.lower() not in ctx_compact:
                missing.append(f"route:{route}")

        # Strip string literals before scanning code identifiers so route words aren't double-counted
        seg_no_strings = re.sub(r'"[^"]*"|\'[^\']*\'', " ", seg)

        # Check multi-digit numeric literals in code (e.g. 1000, 422)
        for num_lit in re.findall(r"(?<![a-zA-Z0-9_])(\d{2,})(?![a-zA-Z0-9_])", seg_no_strings):
            if num_lit not in ctx_compact:
                missing.append(f"val:{num_lit}")

        # Check meaningful code symbols (snake_case, PascalCase, useXxx hooks, function calls)
        for ident in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]{2,})\b", seg_no_strings):
            if ident.lower() in _GROUNDING_BUILTIN_IGNORE:
                continue
            is_symbol = (
                "_" in ident
                or ident.startswith("use")
                or bool(re.match(r"^[A-Z][a-zA-Z0-9]+$", ident))
                or bool(re.search(rf"\b{re.escape(ident)}\s*\(", seg_no_strings))
            )
            if is_symbol and ident.lower() not in ctx_lower:
                missing.append(f"ident:{ident}")

    deduped = list(dict.fromkeys(missing))
    return len(deduped) == 0, deduped


def kb_answer_node(state: PipelineState) -> dict:
    ctx = state["kb_context"]
    raw = (_KB_ANS | power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "ctx": ctx,
    })
    return {
        "answer": _clean_answer(raw, _extract_context_urls(ctx)),
        "source": "knowledge_base",
        "route_tier": "fast",
    }


# ━━━━━━━━━━━━━━━━━━  NODE 4 — TAVILY WEB SEARCH  ━━━━━━━━━━━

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


def _fmt_tavily(raw, official_only: bool = False) -> str:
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
            url = (r.get("url") or "").strip()
            if official_only and not _is_official_url(url):
                continue
            parts.append(f"[Web] {url}\n{r.get('content', '')}")
        elif not official_only:
            parts.append(str(r))
    if parts:
        return "\n\n".join(parts)
    return "No official documentation results found." if official_only else "No search results found."


def official_tavily_tool(max_results: int = 3) -> TavilySearch:
    """Create a Tavily search tool restricted strictly to official documentation domains."""
    return TavilySearch(max_results=max_results, include_domains=OFFICIAL_DOMAINS)


def tavily_search_node(state: PipelineState) -> dict:
    try:
        raw = official_tavily_tool(max_results=5).invoke(state["question"])
        txt = _fmt_tavily(raw, official_only=True)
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
    web_ctx = state.get("web_context", "")
    if not _extract_context_urls(web_ctx) and not re.search(r"https?://\S+", web_ctx):
        return {
            "web_score": 1,
            "web_score_detail": "No official web sources found → score=1/10",
        }

    raw = (_WEB_EVAL | fast_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "ctx": web_ctx,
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
    urls = list(dict.fromkeys(_extract_context_urls(kb) + re.findall(r"(?m)^\[Web\]\s*(https?://\S+)", web)))
    return {"answer": _clean_answer(raw, urls), "source": "kb_and_web"}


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
        raw = official_tavily_tool(max_results=5).invoke(refined)
        txt = _fmt_tavily(raw, official_only=True)
    except Exception as e:
        txt = f"Deep search error: {e}"

    return {"deep_context": _trunc(txt, MAX_DEEP_CTX)}


# ━━━━━━━━━━━━━━━━━━  NODE 8 — FINAL ANSWER  ━━━━━━━━━━━━━━━━

_FINAL_ANS = ChatPromptTemplate.from_messages([
    ("system", _BASE_ANS_RULES),
    ("human", "Q: {q}\n\nAll Context:\n{ctx}"),
])


def _is_empty_search_result(txt: str | None) -> bool:
    s = (txt or "").strip()
    return not s or s.startswith(("No official documentation", "No search results", "Search error:", "Deep search error:"))


def final_answer_node(state: PipelineState) -> dict:
    web_ctx = state.get("web_context")
    deep_ctx = state.get("deep_context")
    if (
        state.get("kb_score", 0) < KB_SCORE_THRESHOLD
        and _is_empty_search_result(web_ctx)
        and _is_empty_search_result(deep_ctx)
    ):
        return {
            "answer": "I couldn't find this in the official docs.",
            "source": "sufficiency_refusal",
        }

    # Reserve explicit budgets so full KB/Web contexts never crowd out deep_context
    budget_map = [
        ("KB Context", state.get("kb_context"), 1150),
        ("Web Context", web_ctx, 1150),
        ("Deep Research", deep_ctx, 2050),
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


# ━━━━━━━━━━━━━━━━━━━━━  ROUTING  ━━━━━━━━━━━━━━━━━━━━━━━━━━━

def route_guardrail(state: PipelineState) -> str:
    return "kb_search" if state.get("is_relevant") else END


def route_kb(state: PipelineState) -> str:
    if SUFFICIENCY_CHECK:
        if _should_use_fast_path(state):
            return "kb_answer"
        return "kb_sufficiency"
    return "kb_answer" if state.get("kb_score", 0) >= KB_SCORE_THRESHOLD else "tavily_search"


def route_kb_sufficiency(state: PipelineState) -> str:
    if not state.get("unanswered_parts") and state.get("supported_parts"):
        return "sufficiency_answer"
    return "official_tavily_search"


def route_web(state: PipelineState) -> str:
    return "web_answer" if state.get("web_score", 0) >= WEB_SCORE_THRESHOLD else "deep_research"


def route_fast_answer(state: PipelineState) -> str:
    """Escalate a fast-path answer to the deep path if code/params/values aren't grounded in KB."""
    if SUFFICIENCY_CHECK and FAST_PATH_ROUTING:
        grounded, _ = _fast_path_answer_grounded(state.get("answer", ""), state.get("kb_context", ""))
        if not grounded:
            return "kb_sufficiency"
    return END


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
    g.add_node("tavily_search",          tavily_search_node)
    g.add_node("web_evaluate",           web_evaluate_node)
    g.add_node("web_answer",             web_answer_node)
    g.add_node("deep_research",          deep_research_node)
    g.add_node("final_answer",           final_answer_node)

    g.set_entry_point("guardrail")

    g.add_conditional_edges("guardrail", route_guardrail,
                            {"kb_search": "kb_search", END: END})

    g.add_conditional_edges("kb_search", route_kb,
                            {
                                "kb_answer": "kb_answer",
                                "tavily_search": "tavily_search",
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

    g.add_edge("tavily_search", "web_evaluate")

    g.add_conditional_edges("web_evaluate", route_web,
                            {"web_answer": "web_answer", "deep_research": "deep_research"})

    g.add_edge("web_answer", END)
    g.add_edge("deep_research", "final_answer")
    g.add_edge("final_answer", END)

    return g.compile()


# ━━━━━━━━━━━━━━━━━━━━━━━  CLI  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_LABELS = {
    "guardrail":           "⛔ Guardrail",
    "clarification":       "❓ Clarification Needed",
    "knowledge_base":      "📚 Knowledge Base",
    "kb_and_web":          "📚 KB + 🌐 Web",
    "deep_research":       "🔬 Deep Research",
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
            if not SUFFICIENCY_CHECK:
                yield ("token", chunk)
        final_ans = _clean_answer("".join(buf), _extract_context_urls(state["kb_context"]))
        if SUFFICIENCY_CHECK and FAST_PATH_ROUTING:
            grounded, missing_tokens = _fast_path_answer_grounded(final_ans, state["kb_context"])
            if not grounded:
                yield ("status", f"⚠️ Fast path used unretrieved code/values ({', '.join(missing_tokens[:3])}) → switching to Deep Path")
                next_node = "kb_sufficiency"
            else:
                yield ("token", final_ans)
        if next_node == "kb_answer":
            state.update({"answer": final_ans, "source": "knowledge_base"})
            if use_cache:
                store_cached_answer(question, dict(state))
            yield ("done", dict(state))
            return

    if not SUFFICIENCY_CHECK:
        yield ("status", "🌐 Standard Web Fallback")
        state.update(tavily_search_node(state))
        state.update(web_evaluate_node(state))
        if route_web(state) == "web_answer":
            state.update(web_answer_node(state))
        else:
            state.update(deep_research_node(state))
            state.update(final_answer_node(state))
        yield ("token", state.get("answer", ""))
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

        if result.get("web_score"):
            print(f"  Web Score : {result['web_score']}/10  "
                  f"{'✅ Good' if result['web_score'] >= WEB_SCORE_THRESHOLD else '→ Deep Research'}")
        if result.get("web_score_detail"):
            print(f"    {result['web_score_detail']}")


if __name__ == "__main__":
    main()
