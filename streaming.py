"""Streaming query execution with early KB output and deep-path fallback."""

from collections.abc import Iterator
from typing import Any

from langchain_core.output_parsers import StrOutputParser


def stream_ask(question: str, use_cache: bool = True) -> Iterator[tuple[str, object]]:
    """
    Stream progress, tokens, and final state.
    Fast path: retrieve -> relevance rule -> stream KB answer.
    Deep path: grade KB -> stream any KB-supported part early -> announce search progress ->
               parallel official search + grade within DEEP_PATH_TIMEOUT_S -> stream addendum or refusal.
    """
    import main

    if use_cache:
        cached = main.lookup_cached_answer(question)
        if cached is not None:
            yield ("status", "💾 Cache Hit (language + version verified)")
            yield ("token", cached["answer"])
            yield ("done", cached)
            return

    state: dict[str, Any] = {"question": question}
    g_res = main.guardrail_node(state)
    state.update(g_res)
    if not state.get("is_relevant"):
        state["route_tier"] = "guardrail"
        yield ("token", state.get("answer", ""))
        yield ("done", dict(state))
        return

    kb_res = main.kb_search_node(state)
    state.update(kb_res)
    next_node = main.route_kb(state)

    if next_node == "kb_answer":
        state["route_tier"] = "fast"
        yield ("status", f"⚡ Fast Path (KB {state.get('kb_score', 0)}/10, single-topic match)")
        buf: list[str] = []
        for chunk in (main._KB_ANS | main.power_llm() | StrOutputParser()).stream(
            {"q": question, "ctx": state["kb_context"]}
        ):
            buf.append(chunk)
        final_ans = main._clean_answer("".join(buf), main._extract_context_urls(state["kb_context"]))
        if main.FAST_PATH_ROUTING:
            grounded, missing_tokens = main._fast_path_answer_grounded(final_ans, state["kb_context"])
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
                main.store_cached_answer(question, dict(state))
            yield ("done", dict(state))
            return

    # Deep path with early useful output + live progress
    state["route_tier"] = "deep"
    yield ("status", f"🔎 Deep Path (KB {state.get('kb_score', 0)}/10 → grading parts)")
    state.update(main.kb_sufficiency_node(state))
    kb_sup = list(state.get("supported_parts") or [])
    missing = list(state.get("unanswered_parts") or [])

    if not missing and kb_sup:
        sup_lines = "\n".join(f"- {p['part']} (supported by {p['source']}, URL: {p['url']})" for p in kb_sup)
        buf = []
        for chunk in (main._SUFFICIENCY_ANS | main.power_llm() | StrOutputParser()).stream({
            "q": question,
            "supported": sup_lines,
            "unsupported": "— none —",
            "ctx": state.get("verified_context", ""),
        }):
            buf.append(chunk)
            yield ("token", chunk)
        final_ans = main._clean_answer("".join(buf), [p["url"] for p in kb_sup])
        state.update({"answer": final_ans, "source": "knowledge_base"})
        if use_cache:
            main.store_cached_answer(question, dict(state))
        yield ("done", dict(state))
        return

    # Stream verified KB parts early before starting external search
    early_text = ""
    if kb_sup:
        sup_lines = "\n".join(f"- {p['part']} (supported by {p['source']}, URL: {p['url']})" for p in kb_sup)
        early_buf: list[str] = []
        for chunk in (main._PARTIAL_STREAM_ANS | main.power_llm() | StrOutputParser()).stream({
            "already_answered": "— none —",
            "supported": sup_lines,
            "ctx": state.get("verified_context", ""),
        }):
            early_buf.append(chunk)
            yield ("token", chunk)
        early_text = main._clean_answer("".join(early_buf), [p["url"] for p in kb_sup])

    topic_preview = "; ".join(missing[:2])
    progress_msg = f"\n\nChecking official docs & GitHub issues for: {topic_preview}…\n\n"
    yield ("status", progress_msg.strip())
    yield ("token", progress_msg)

    state.update(main.official_tavily_search_node(state))
    state.update(main.web_sufficiency_node(state))

    web_only_sup = [p for p in (state.get("supported_parts") or []) if p not in kb_sup]
    still_missing = list(state.get("unanswered_parts") or [])
    timed_out = set(state.get("timed_out_parts") or [])

    if not kb_sup and not web_only_sup:
        refusal = main.sufficiency_answer_node(state)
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
        web_raw = (main._PARTIAL_STREAM_ANS | main.power_llm() | StrOutputParser()).invoke({
            "already_answered": already_lines,
            "supported": web_lines,
            "ctx": followup_ctx,
        })
        followup_ans = main._clean_answer(web_raw, [p["url"] for p in web_only_sup])
        grounded, _ = main._fast_path_answer_grounded(followup_ans, followup_ctx)
        if not grounded:
            followup_ans = "I couldn't find this in the official docs."
        followup_parts.append(followup_ans)
        yield ("token", followup_ans)

    if still_missing:
        refusal_block = "**Unanswered Parts**\n" + main._format_unanswered_lines(still_missing, timed_out)
        prefix = "\n\n" if followup_parts else ""
        followup_parts.append(refusal_block)
        yield ("token", prefix + refusal_block)

    combined_ans = "\n\n".join(part for part in [early_text, *followup_parts] if part)
    used_web = bool(web_only_sup)
    src = ("kb_and_web" if used_web else "partial_sufficiency") if still_missing else ("kb_and_web" if used_web else "knowledge_base")
    state.update({"answer": combined_ans, "source": src})
    if use_cache:
        main.store_cached_answer(question, dict(state))
    yield ("done", dict(state))
