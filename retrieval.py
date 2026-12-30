"""KB similarity retrieval, diversity ranking, and fast-path grounded answering."""

import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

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


def kb_search_node(state: dict[str, Any]) -> dict:
    import main

    results = main.vs().similarity_search_with_score(state["question"], k=main.KB_CANDIDATE_K)

    if not results:
        return {"kb_context": "", "kb_score": 0, "kb_top_kw": 0.0, "kb_score_detail": "No chunks found"}

    q_tokens = main._tokenize(state["question"]) or set(re.findall(r"[a-z0-9_]+", state["question"].lower()))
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

    while remaining and len(selected) < main.KB_TOP_K:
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
            f"{main._trunc(d.page_content, main.MAX_CHUNK_CTX)}"
        )

    return {
        "kb_context": main._trunc("\n\n---\n\n".join(parts), main.MAX_KB_CTX),
        "kb_score": final,
        "kb_top_kw": max((s["kw"] for s in top3), default=0.0),
        "kb_score_detail": detail,
    }


def _fast_path_answer_grounded(answer: str, kb_context: str) -> tuple[bool, list[str]]:
    """Verify code identifiers, parameters, and literal values in a fast-path answer appear in kb_context."""
    import main

    body = re.split(r"(?im)^(?:#{1,4}\s*|\*{2})?sources?(?:\*{2})?:?", answer, maxsplit=1)[0]
    ctx_lower = main._norm_ws(kb_context).lower()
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


def kb_answer_node(state: dict[str, Any]) -> dict:
    import main

    ctx = state["kb_context"]
    raw = (_KB_ANS | main.power_llm() | StrOutputParser()).invoke({
        "q": state["question"],
        "ctx": ctx,
    })
    return {
        "answer": main._clean_answer(raw, main._extract_context_urls(ctx)),
        "source": "knowledge_base",
        "route_tier": "fast",
    }
