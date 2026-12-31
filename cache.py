"""Verified answer cache keyed strictly by (language, version)."""

import re

PINNED_VERSIONS: dict[str, str] = {
    "go": "1.24",
    "java": "21",
    "fastapi": "0.168.5",
    "pydantic": "2.14.4",
    "python": "3.15.3",
    "typescript": "6.0",
    "express": "5.3.0",
    "nodejs": "26.15.1",
    "postgresql": "19.0",
    "rest": "rfc9110",
    "redis": "latest",
    "system_design": "latest",
}

_TECH_SIGNATURES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("go", ("go", "golang", "goroutine", "goroutines", "net/http", "database/sql", "sync.mutex", "waitgroup", "context.withtimeout")),
    ("java", ("java", "spring", "spring boot", "spring security", "virtual threads", "actuator", "servlet")),
    ("fastapi", ("fastapi", "apirouter", "depends", "httpexception", "backgroundtasks", "streamingresponse", "lifespan", "starlette", "uvicorn")),
    ("pydantic", ("pydantic", "basemodel", "field_validator", "model_validator", "typeadapter")),
    ("python", ("python", "asyncio", "taskgroup", "asynccontextmanager", "cpython", "pytest", "pip")),
    ("typescript", ("typescript", "tsconfig", "interface", "keyof")),
    ("express", ("express", "expressjs", "router")),
    ("nodejs", ("node.js", "nodejs", "node", "npm", "event loop")),
    ("postgresql", ("postgresql", "postgres", "psql", "mvcc", "btree", "gin", "vacuum")),
    ("rest", ("rest api", "http", "cors", "status code")),
    ("redis", ("redis", "pubsub", "redis streams", "consumer group")),
    ("system_design", ("system design", "sharding", "consistent hashing", "load balancer", "cap theorem", "cache-aside", "write-through", "write-back", "rate limiter", "replication lag")),
)

# Cache bucketed strictly by (language_key, version_key) -> list of entries
_ANSWER_CACHE: dict[tuple[str, str], list[dict]] = {}


def clear_answer_cache() -> None:
    """Clear the in-memory verified answer cache."""
    _ANSWER_CACHE.clear()


def _detect_technologies(question: str) -> list[str]:
    import main

    ql = question.lower()
    hits = [tech for tech, kws in _TECH_SIGNATURES if any(main._contains_term(ql, kw) for kw in kws)]
    return hits


def _detect_lang_and_version(question: str, kb_context: str = "") -> tuple[str, str]:
    """Infer canonical (language, version) key so stale versions/other languages never collide."""
    import main

    ql = question.lower()
    techs = _detect_technologies(question)
    if not techs and kb_context:
        kl = kb_context.lower()
        techs = [t for t in PINNED_VERSIONS if main._contains_term(kl, t)]
    lang_key = "+".join(sorted(dict.fromkeys(techs))) if techs else "general"

    # Extract explicit version from question (e.g. "Go 1.24", "Java 21", "Python 3.12", "Pydantic v1", "Express 5")
    ver_matches = re.findall(
        r"\b(?:go|java|spring(?:\s+boot)?|fastapi|pydantic|python|typescript|express|node(?:\.js|js)?|postgres(?:ql)?|redis)\s+v?(\d+(?:\.\d+){0,2})\b",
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
    import main

    if not main.ENABLE_ANSWER_CACHE:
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

    q_tokens = main._tokenize(question) or set(norm_q.split())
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
    import main

    if not main.ENABLE_ANSWER_CACHE:
        return
    src = result.get("source", "")
    ans = (result.get("answer") or "").strip()
    if not ans or src in {"error", "guardrail", "capability", "sufficiency_refusal", "partial_sufficiency"}:
        return
    if result.get("unanswered_parts") or result.get("timed_out_parts"):
        return

    bucket_key = _detect_lang_and_version(question, result.get("kb_context", ""))
    norm_q = _cache_norm_question(question)
    tokens = main._tokenize(question) or set(norm_q.split())
    bucket = _ANSWER_CACHE.setdefault(bucket_key, [])
    for existing in bucket:
        if existing["norm_q"] == norm_q:
            existing["result"] = dict(result)
            return
    bucket.append({"norm_q": norm_q, "tokens": tokens, "result": dict(result)})
