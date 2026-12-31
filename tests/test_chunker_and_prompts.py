"""Unit tests for heading-aware official doc chunking, stable IDs, and updated KB prompts."""

from langchain_core.documents import Document

import main
from knowledge_base.official_loader import chunk_html_by_heading


def test_chunk_html_by_heading_preserves_code_blocks_and_metadata():
    sample_html = """
    <article>
      <h1 id="top">useMemo</h1>
      <p>Intro paragraph explaining memoization in React components.</p>
      <h2 id="usage">Usage</h2>
      <p>Pass a calculation function and dependency array:</p>
      <pre><code class="language-jsx">const visibleTodos = useMemo(
  () => filterTodos(todos, tab),
  [todos, tab]
);
// keep this multi-line code block intact across chunks!</code></pre>
    </article>
    """
    records_a = chunk_html_by_heading(
        sample_html,
        technology="React",
        version="19.3",
        base_url="https://react.dev/reference/react/useMemo",
        tier=1,
        fetched_at="2026-12-27T07:30:00Z",
        max_chunk_chars=80,  # tiny limit to verify code block stays whole
    )
    records_b = chunk_html_by_heading(
        sample_html,
        technology="React",
        version="19.3",
        base_url="https://react.dev/reference/react/useMemo",
        tier=1,
        fetched_at="2026-12-27T08:00:00Z",  # different fetch time must keep same ID
        max_chunk_chars=80,
    )

    assert len(records_a) >= 2
    assert [r.id for r in records_a] == [r.id for r in records_b]

    code_chunks = [r for r in records_a if "filterTodos(todos, tab)" in r.document.page_content]
    assert len(code_chunks) == 1
    assert code_chunks[0].document.page_content.count("```") == 2

    for r in records_a:
        meta = r.document.metadata
        assert meta["technology"] == "React"
        assert meta["version"] == "19.3"
        assert meta["tier"] == 1
        assert meta["url"].startswith("https://react.dev/reference/react/useMemo")
        assert meta["section"]
        assert meta["fetched_at"] == "2026-12-27T07:30:00Z"


def test_chunk_html_repeated_headings_produce_unique_ids():
    html = """
    <article>
      <h2 id="usage">Usage</h2>
      <h3>Note</h3>
      <p>First note callout with enough content to pass minimum threshold.</p>
      <h3>Note</h3>
      <p>Second note callout with enough content to pass minimum threshold.</p>
    </article>
    """
    records = chunk_html_by_heading(
        html,
        technology="React",
        version="19.3",
        base_url="https://react.dev/reference/react/Suspense",
    )
    assert len(records) == 2
    assert len({r.id for r in records}) == 2


def test_kb_search_formats_new_official_metadata(monkeypatch):
    doc = Document(
        page_content="## Dependencies\n\nUse Annotated with Depends.",
        metadata={
            "technology": "FastAPI",
            "version": "0.168.5",
            "url": "https://fastapi.tiangolo.com/tutorial/dependencies/#import-depends",
            "section": "Dependencies > Import Depends",
            "tier": 1,
            "fetched_at": "2026-12-27T07:30:00Z",
        },
    )

    class _FakeVS:
        def similarity_search_with_score(self, q, k=5):
            return [(doc, 0.85)]

    monkeypatch.setattr(main, "vs", lambda: _FakeVS())
    res = main.kb_search_node({"question": "How does Depends work in FastAPI?"})

    assert "FastAPI v0.168.5" in res["kb_context"]
    assert "Dependencies > Import Depends" in res["kb_context"]
    assert "(Tier 1)" in res["kb_context"]
    assert "https://fastapi.tiangolo.com/tutorial/dependencies/#import-depends" in res["kb_context"]
    assert "[FastAPI 0.168.5]" in res["kb_score_detail"]


def test_kb_search_promotes_multi_entity_and_url_diversity(monkeypatch):
    # 3 chunks from useFormStatus + 1 chunk from useActionState
    candidates = [
        (
            Document(
                page_content="useFormStatus pending status inside form submit button.",
                metadata={"technology": "React", "version": "19.3", "url": "https://react.dev/reference/react-dom/hooks/useFormStatus#a", "section": "A", "tier": 1},
            ),
            0.80,
        ),
        (
            Document(
                page_content="useFormStatus returns pending boolean and data for parent form.",
                metadata={"technology": "React", "version": "19.3", "url": "https://react.dev/reference/react-dom/hooks/useFormStatus#b", "section": "B", "tier": 1},
            ),
            0.79,
        ),
        (
            Document(
                page_content="useFormStatus requires rendering inside a form element.",
                metadata={"technology": "React", "version": "19.3", "url": "https://react.dev/reference/react-dom/hooks/useFormStatus#c", "section": "C", "tier": 1},
            ),
            0.78,
        ),
        (
            Document(
                page_content="useActionState returns state, dispatchAction, and isPending for form actions.",
                metadata={"technology": "React", "version": "19.3", "url": "https://react.dev/reference/react/useActionState#ref", "section": "useActionState", "tier": 1},
            ),
            0.68,
        ),
    ]

    class _FakeMultiVS:
        def similarity_search_with_score(self, q, k=16):
            return candidates

    monkeypatch.setattr(main, "vs", lambda: _FakeMultiVS())
    res = main.kb_search_node({"question": "How do useActionState and useFormStatus handle form submissions?"})
    ctx = res["kb_context"]
    assert "useActionState" in ctx
    assert "useFormStatus" in ctx
    # Per-URL cap promotes useActionState into KB Source 3 ahead of the 3rd useFormStatus chunk
    assert ctx.index("https://react.dev/reference/react/useActionState#ref") < ctx.index(
        "https://react.dev/reference/react-dom/hooks/useFormStatus#c"
    )


def test_chunk_html_strips_sphinx_and_mdn_toc_sidebars():
    mdn_html = """
    <main id="content" class="layout__content">
      <aside class="layout__right-sidebar reference-layout__toc">
        <ul><li>In this article</li><li>Closures</li></ul>
      </aside>
      <h1 id="closures">Closures</h1>
      <p>A closure gives a function access to its outer scope from an inner function.</p>
    </main>
    """
    recs = chunk_html_by_heading(
        mdn_html,
        technology="JavaScript",
        version="Living",
        base_url="https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Closures",
    )
    assert len(recs) == 1
    assert "In this article" not in recs[0].document.page_content
    assert "outer scope" in recs[0].document.page_content


def test_approved_sources_cover_all_backend_and_system_design_sources():
    from knowledge_base.official_loader import APPROVED_SOURCES

    expected = {
        "go", "java", "fastapi", "pydantic", "python", "typescript",
        "express", "nodejs", "postgresql", "rest_apis", "redis", "system_design",
    }
    assert set(APPROVED_SOURCES.keys()) == expected
    assert sum(len(spec["urls"]) for spec in APPROVED_SOURCES.values()) == 88


def test_clean_answer_strips_oai_markers_and_adds_sources():
    raw = "useMemo caches values【1†https://react.dev/reference/react/useMemo】."
    cleaned = main._clean_answer(raw)
    assert "【" not in cleaned
    assert "】" not in cleaned
    assert "**Sources**" in cleaned
    assert "https://react.dev/reference/react/useMemo" in cleaned


def test_kb_prompts_reflect_official_backend_and_system_design_sources():
    for prompt in (main._KB_ANS,):
        sys_msg = prompt.messages[0].prompt.template
        assert "Go 1.24" in sys_msg
        assert "0.168.5" in sys_msg
        assert "2.14.4" in sys_msg
        assert "PostgreSQL 19.0" in sys_msg
        assert "not found in the retrieved sources" in sys_msg.lower()
