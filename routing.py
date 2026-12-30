"""Fast/deep routing helpers and LangGraph conditional edge functions."""

import re
from typing import Any

from langgraph.graph import END

_MULTIPART_RE = re.compile(
    r"\b(?:compare|differentiate|difference\s+between|vs\.?|versus|both|respectively)\b"
    r"|\b(?:and\s+(?:how|what|why|when|where|which|does|do|can|is|are|should|what's)|also|in\s+addition|plus)\b",
    re.IGNORECASE,
)


def _is_multi_part_question(question: str) -> bool:
    """Simple deterministic rules for detecting compound or multi-part questions."""
    import main

    q = question.strip()
    if q.count("?") > 1:
        return True
    if ";" in q and len([c for c in q.split(";") if c.strip()]) > 1:
        return True
    if _MULTIPART_RE.search(q):
        return True
    # Only count distinct non-overlapping ecosystem groups so "Python asyncio" or "React JSX" stays single-topic
    techs = set(main._detect_technologies(q))
    if "python" in techs and ("fastapi" in techs or "pydantic" in techs):
        techs.discard("python")
    if "javascript" in techs and ("react" in techs or "nodejs" in techs or "express" in techs):
        techs.discard("javascript")
    if "nodejs" in techs and "express" in techs:
        techs.discard("nodejs")
    if len(techs) > 1:
        return True
    return len(q.split()) > 22


def _should_use_fast_path(state: dict[str, Any]) -> bool:
    """Use fast path when retrieval is strong/well-matched and question is single-part."""
    import main

    if not main.FAST_PATH_ROUTING:
        return False
    if state.get("kb_score", 0) < main.KB_SCORE_THRESHOLD:
        return False
    if state.get("kb_top_kw", 0.0) < main.MIN_FAST_KW:
        return False
    return not _is_multi_part_question(state["question"])


def route_guardrail(state: dict[str, Any]) -> str:
    return "kb_search" if state.get("is_relevant") else END


def route_kb(state: dict[str, Any]) -> str:
    return "kb_answer" if _should_use_fast_path(state) else "kb_sufficiency"


def route_kb_sufficiency(state: dict[str, Any]) -> str:
    if not state.get("unanswered_parts") and state.get("supported_parts"):
        return "sufficiency_answer"
    return "official_tavily_search"


def route_fast_answer(state: dict[str, Any]) -> str:
    """Escalate a fast-path answer to the deep path if code/params/values aren't grounded in KB."""
    import main

    if main.FAST_PATH_ROUTING:
        grounded, _ = main._fast_path_answer_grounded(state.get("answer", ""), state.get("kb_context", ""))
        if not grounded:
            return "kb_sufficiency"
    return END
