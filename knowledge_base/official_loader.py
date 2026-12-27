"""Heading-aware official documentation chunker and Qdrant ingestion utility."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import requests
from bs4 import BeautifulSoup, Tag
from langchain_core.documents import Document

from knowledge_base.vector_store import COLLECTION_NAME, VECTOR_SIZE, init_vector_store

APPROVED_SOURCES: dict[str, dict] = {
    "react": {
        "technology": "React",
        "version": "19.3",
        "tier": 1,
        "urls": [
            "https://react.dev/reference/react/useMemo",
            "https://react.dev/reference/react/useCallback",
            "https://react.dev/reference/react/useState",
            "https://react.dev/learn/queueing-a-series-of-state-updates",
            "https://react.dev/reference/react/useEffect",
            "https://react.dev/reference/react/StrictMode",
            "https://react.dev/reference/rules/rules-of-hooks",
            "https://react.dev/learn/scaling-up-with-reducer-and-context",
            "https://react.dev/learn/extracting-state-logic-into-a-reducer",
            "https://react.dev/reference/react/useReducer",
            "https://react.dev/reference/react/useRef",
            "https://react.dev/learn/referencing-values-with-refs",
            "https://react.dev/learn/rendering-lists",
            "https://react.dev/reference/react-dom/components/common",
            "https://react.dev/learn/writing-markup-with-jsx",
            "https://react.dev/reference/react/Suspense",
            "https://react.dev/reference/react/lazy",
            "https://react.dev/reference/react/useActionState",
            "https://react.dev/reference/react-dom/hooks/useFormStatus",
        ],
    },
    "fastapi": {
        "technology": "FastAPI",
        "version": "0.168.5",
        "tier": 1,
        "urls": [
            "https://fastapi.tiangolo.com/tutorial/path-params/",
            "https://fastapi.tiangolo.com/tutorial/path-params-numeric-validations/",
            "https://fastapi.tiangolo.com/tutorial/query-params/",
            "https://fastapi.tiangolo.com/tutorial/query-params-str-validations/",
            "https://fastapi.tiangolo.com/tutorial/body/",
            "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "https://fastapi.tiangolo.com/tutorial/dependencies/sub-dependencies/",
            "https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/",
            "https://fastapi.tiangolo.com/async/",
            "https://fastapi.tiangolo.com/tutorial/handling-errors/",
            "https://fastapi.tiangolo.com/tutorial/cors/",
            "https://fastapi.tiangolo.com/tutorial/middleware/",
            "https://fastapi.tiangolo.com/advanced/lifespan/",
            "https://fastapi.tiangolo.com/tutorial/bigger-applications/",
            "https://fastapi.tiangolo.com/tutorial/background-tasks/",
            "https://fastapi.tiangolo.com/advanced/custom-response/",
        ],
    },
    "pydantic": {
        "technology": "Pydantic",
        "version": "2.14.4",
        "tier": 1,
        "urls": [
            "https://pydantic.dev/docs/validation/latest/get-started/",
            "https://pydantic.dev/docs/validation/latest/concepts/models/",
            "https://pydantic.dev/docs/validation/latest/concepts/json_schema/",
        ],
    },
    "python": {
        "technology": "Python",
        "version": "3.15.3",
        "tier": 1,
        "urls": [
            "https://docs.python.org/3/tutorial/datastructures.html",
            "https://docs.python.org/3/tutorial/controlflow.html",
            "https://docs.python.org/3/tutorial/errors.html",
            "https://docs.python.org/3/tutorial/classes.html",
            "https://docs.python.org/3/builtins/functions.html",
            "https://docs.python.org/3/library/typing.html",
            "https://docs.python.org/3/library/asyncio.html",
            "https://docs.python.org/3/library/pathlib.html",
            "https://docs.python.org/3/library/json.html",
        ],
    },
    "javascript": {
        "technology": "JavaScript",
        "version": "Living",
        "tier": 1,
        "urls": [
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Closures",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Using_promises",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Modules",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Inheritance_and_the_prototype_chain",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Statements/async_function",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Promise",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Object",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/this",
        ],
    },
    "typescript": {
        "technology": "TypeScript",
        "version": "6.0",
        "tier": 1,
        "urls": [
            "https://www.typescriptlang.org/docs/handbook/2/everyday-types.html",
            "https://www.typescriptlang.org/docs/handbook/2/narrowing.html",
            "https://www.typescriptlang.org/docs/handbook/2/functions.html",
            "https://www.typescriptlang.org/docs/handbook/2/objects.html",
            "https://www.typescriptlang.org/docs/handbook/2/generics.html",
            "https://www.typescriptlang.org/docs/handbook/2/conditional-types.html",
            "https://www.typescriptlang.org/docs/handbook/2/mapped-types.html",
            "https://www.typescriptlang.org/docs/handbook/utility-types.html",
            "https://www.typescriptlang.org/docs/handbook/2/modules.html",
            "https://www.typescriptlang.org/tsconfig/",
        ],
    },
    "html": {
        "technology": "HTML",
        "version": "Living",
        "tier": 1,
        "urls": [
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/div",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/span",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/form",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/input",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/button",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Global_attributes",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Guides/Constraint_validation",
            "https://developer.mozilla.org/en-US/docs/Web/HTML/Guides/Responsive_images",
        ],
    },
    "css": {
        "technology": "CSS",
        "version": "Living",
        "tier": 1,
        "urls": [
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Box_model/Introduction",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Flexible_box_layout/Basic_concepts",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Grid_layout/Basic_concepts",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Cascade/Specificity",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Cascade/Introduction",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/display",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/position",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Selectors/:has",
            "https://developer.mozilla.org/en-US/docs/Web/CSS/How_to/Layout_cookbook/Center_an_element",
        ],
    },
    "express": {
        "technology": "Express",
        "version": "5.3.0",
        "tier": 1,
        "urls": [
            "https://expressjs.com/en/5x/starter/basic-routing/",
            "https://expressjs.com/en/5x/guide/routing/",
            "https://expressjs.com/en/5x/guide/writing-middleware/",
            "https://expressjs.com/en/5x/guide/using-middleware/",
            "https://expressjs.com/en/5x/guide/error-handling/",
            "https://expressjs.com/en/guide/migrating-5/",
            "https://expressjs.com/en/5x/api/express/",
            "https://expressjs.com/en/5x/api/router/",
            "https://expressjs.com/en/5x/api/request/",
            "https://expressjs.com/en/5x/api/response/",
        ],
    },
    "nodejs": {
        "technology": "Node.js",
        "version": "26.15.1",
        "tier": 1,
        "urls": [
            "https://nodejs.org/learn/asynchronous-work/event-loop-timers-and-nexttick",
            "https://nodejs.org/learn/typescript/run-natively",
            "https://nodejs.org/docs/latest/api/esm.html",
            "https://nodejs.org/docs/latest/api/modules.html",
            "https://nodejs.org/docs/latest/api/http.html",
            "https://nodejs.org/docs/latest/api/stream.html",
            "https://nodejs.org/docs/latest/api/errors.html",
            "https://nodejs.org/docs/latest/api/environment_variables.html",
        ],
    },
    "postgresql": {
        "technology": "PostgreSQL",
        "version": "19.0",
        "tier": 1,
        "urls": [
            "https://www.postgresql.org/docs/current/sql-select.html",
            "https://www.postgresql.org/docs/current/sql-createtable.html",
            "https://www.postgresql.org/docs/current/indexes-types.html",
            "https://www.postgresql.org/docs/current/mvcc.html",
            "https://www.postgresql.org/docs/current/using-explain.html",
            "https://www.postgresql.org/docs/current/routine-vacuuming.html",
            "https://www.postgresql.org/docs/current/ddl-constraints.html",
            "https://www.postgresql.org/docs/current/errcodes-appendix.html",
        ],
    },
    "git": {
        "technology": "Git",
        "version": "2.98.0",
        "tier": 1,
        "urls": [
            "https://git-scm.com/docs/git-init",
            "https://git-scm.com/docs/git-branch",
            "https://git-scm.com/docs/git-switch",
            "https://git-scm.com/docs/git-restore",
            "https://git-scm.com/docs/git-merge",
            "https://git-scm.com/docs/git-rebase",
            "https://git-scm.com/docs/git-reset",
            "https://git-scm.com/docs/git-reflog",
            "https://git-scm.com/docs/git-log",
            "https://git-scm.com/docs/git-config",
        ],
    },
    "rest_apis": {
        "technology": "REST APIs",
        "version": "RFC 9110 / Living",
        "tier": 1,
        "urls": [
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Overview",
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Methods",
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status",
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS",
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Caching",
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Authentication",
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers",
        ],
    },
}

_HEADING_TAGS = {"h1", "h2", "h3", "h4"}
_BLOCK_TAGS = {"h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "table"}


@dataclass(frozen=True)
class ChunkedRecord:
    id: str
    document: Document


def make_stable_chunk_id(
    technology: str,
    version: str,
    url: str,
    section: str,
    chunk_index: int,
) -> str:
    """Return a deterministic UUIDv5 Qdrant point ID for an official doc chunk."""
    seed = f"{technology}|{version}|{url}|{section}|{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def _clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip("¶").strip()


def _detect_code_lang(pre: Tag) -> str:
    classes = list(pre.get("class") or [])
    code = pre.find("code")
    if code and code.get("class"):
        classes.extend(code.get("class") or [])
    for cls in classes:
        if cls.startswith("language-"):
            return cls.removeprefix("language-")
    return ""


def _format_table(table: Tag) -> str:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [_clean_inline(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        if cells:
            rows.append("| " + " | ".join(cells) + " |")
    if len(rows) >= 2:
        col_count = rows[0].count("|") - 1
        sep = "| " + " | ".join(["---"] * max(col_count, 1)) + " |"
        return "\n".join([rows[0], sep, *rows[1:]])
    return "\n".join(rows)


def _strip_boilerplate(root: Tag) -> None:
    for el in root.find_all(["script", "style", "nav", "footer", "button"]):
        el.decompose()
    for aside in root.find_all("aside"):
        cls = " ".join(aside.get("class") or []).lower()
        if "sidebar" in cls or "toc" in cls:
            aside.decompose()
    for toc in root.find_all(id="toc"):
        toc.decompose()
    for details in root.find_all("details"):
        summary = details.find("summary")
        if summary and "ai coding agents" in summary.get_text(" ", strip=True).lower():
            details.decompose()


def _iter_atomic_elements(root: Tag):
    """Walk DOM in order without descending into already-captured block containers."""
    for child in root.children:
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if name in _BLOCK_TAGS:
            yield child
        else:
            yield from _iter_atomic_elements(child)


def chunk_html_by_heading(
    html: str,
    *,
    technology: str,
    version: str,
    base_url: str,
    tier: int = 1,
    fetched_at: str | None = None,
    max_chunk_chars: int = 1500,
) -> list[ChunkedRecord]:
    """
    Parse official doc HTML into heading-scoped chunks while keeping every
    code block (<pre>) whole and assigning deterministic UUIDv5 IDs.
    """
    fetched_at = fetched_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    soup = BeautifulSoup(html, "html.parser")
    root = (
        soup.find("article")
        or soup.find(id="apicontent")
        or soup.find(id="docContent")
        or soup.find(attrs={"role": "main"})
        or soup.find("main")
        or soup.find(id="main")
        or soup.body
        or soup
    )
    _strip_boilerplate(root)

    heading_stack: dict[int, str] = {}
    current_anchor = ""
    sections: list[tuple[str, str, list[str]]] = []
    cur_section = soup.title.string.strip() if soup.title and soup.title.string else technology
    cur_blocks: list[str] = []

    def _flush_section() -> None:
        if cur_blocks:
            section_url = f"{base_url}#{current_anchor}" if current_anchor else base_url
            sections.append((cur_section, section_url, list(cur_blocks)))
            cur_blocks.clear()

    for el in _iter_atomic_elements(root):
        tag = el.name.lower()
        if tag in _HEADING_TAGS:
            heading_text = _clean_inline(el.get_text(" ", strip=True))
            if not heading_text or heading_text.lower() in {"copy page", "copy"}:
                continue
            _flush_section()
            level = int(tag[1])
            heading_stack[level] = heading_text
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]
            cur_section = " > ".join(heading_stack[k] for k in sorted(heading_stack))
            current_anchor = (el.get("id") or "").strip()
            continue

        if tag == "pre":
            code_text = el.get_text().strip("\n")
            if not code_text.strip():
                continue
            lang = _detect_code_lang(el)
            cur_blocks.append(f"```{lang}\n{code_text}\n```")
        elif tag == "table":
            table_md = _format_table(el)
            if table_md.strip():
                cur_blocks.append(table_md)
        elif tag == "li":
            text = _clean_inline(el.get_text(" ", strip=True))
            if text:
                cur_blocks.append(f"- {text}")
        else:
            text = _clean_inline(el.get_text(" ", strip=True))
            if text and text not in {"Copy", "Copy page"}:
                cur_blocks.append(text)

    _flush_section()

    records: list[ChunkedRecord] = []
    section_chunk_counts: dict[tuple[str, str], int] = {}
    for section_title, section_url, blocks in sections:
        grouped_chunks: list[str] = []
        buf: list[str] = []
        buf_len = 0

        for block in blocks:
            block_len = len(block)
            sep_len = 2 if buf else 0
            # Never split a code block or other atomic block; flush buffer first if adding overflows
            if buf and (buf_len + sep_len + block_len > max_chunk_chars):
                grouped_chunks.append("\n\n".join(buf))
                buf = [block]
                buf_len = block_len
            else:
                buf.append(block)
                buf_len += sep_len + block_len

        if buf:
            grouped_chunks.append("\n\n".join(buf))

        key = (section_url, section_title)
        for body in grouped_chunks:
            if len(body.strip()) < 30:
                continue
            chunk_idx = section_chunk_counts.get(key, 0)
            section_chunk_counts[key] = chunk_idx + 1
            content = f"## {section_title}\n\n{body}"
            metadata = {
                "technology": technology,
                "version": version,
                "url": section_url,
                "section": section_title,
                "tier": tier,
                "fetched_at": fetched_at,
            }
            point_id = make_stable_chunk_id(
                technology=technology,
                version=version,
                url=section_url,
                section=section_title,
                chunk_index=chunk_idx,
            )
            records.append(
                ChunkedRecord(
                    id=point_id,
                    document=Document(page_content=content, metadata=metadata),
                )
            )

    return records


def build_dry_run_chunks(
    source_keys: list[str] | None = None,
    max_chunk_chars: int = 1500,
) -> tuple[list[ChunkedRecord], dict]:
    """Fetch approved official pages and return heading-aware chunks plus size stats (no upload)."""
    keys = source_keys or list(APPROVED_SOURCES.keys())
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    all_records: list[ChunkedRecord] = []
    per_tech: dict[str, dict] = {}

    for key in keys:
        spec = APPROVED_SOURCES[key]
        tech = spec["technology"]
        version = spec["version"]
        tier = spec["tier"]
        tech_records: list[ChunkedRecord] = []

        for url in spec["urls"]:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
                resp.encoding = "utf-8"
            chunks = chunk_html_by_heading(
                resp.text,
                technology=tech,
                version=version,
                base_url=resp.url,
                tier=tier,
                fetched_at=fetched_at,
                max_chunk_chars=max_chunk_chars,
            )
            tech_records.extend(chunks)

        per_tech[tech] = {
            "version": version,
            "pages": len(spec["urls"]),
            "chunks": len(tech_records),
        }
        all_records.extend(tech_records)

    raw_text_bytes = sum(len(r.document.page_content.encode("utf-8")) for r in all_records)
    payload_json_bytes = sum(
        len(json.dumps({"page_content": r.document.page_content, "metadata": r.document.metadata}).encode("utf-8"))
        for r in all_records
    )
    # 384 float32 dims = 1536 B/vector; ~1.5x factor covers HNSW links + point overhead
    estimated_vector_bytes = int(len(all_records) * VECTOR_SIZE * 4 * 1.5)
    estimated_total_bytes = payload_json_bytes + estimated_vector_bytes

    stats = {
        "target_collection": COLLECTION_NAME,
        "fetched_at": fetched_at,
        "total_chunks": len(all_records),
        "per_technology": per_tech,
        "raw_text_bytes": raw_text_bytes,
        "payload_json_bytes": payload_json_bytes,
        "estimated_vector_bytes": estimated_vector_bytes,
        "estimated_total_bytes": estimated_total_bytes,
        "estimated_total_mb": round(estimated_total_bytes / (1024 * 1024), 2),
    }
    return all_records, stats


def upload_chunks_to_qdrant(
    records: list[ChunkedRecord],
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 64,
) -> int:
    """Upsert chunked records with deterministic IDs into the target Qdrant collection."""
    vector_store = init_vector_store(collection_name=collection_name)
    total = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        vector_store.add_documents(
            documents=[r.document for r in batch],
            ids=[r.id for r in batch],
        )
        total += len(batch)
    return total


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chunk approved official docs (dry-run by default).")
    parser.add_argument("--upload", action="store_true", help="Upload chunks to Qdrant.")
    parser.add_argument("--samples", type=int, default=10, help="Number of sample chunks to display.")
    args = parser.parse_args()

    chunks, summary = build_dry_run_chunks()
    print("=== DRY RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.upload:
        uploaded = upload_chunks_to_qdrant(chunks)
        print(f"Uploaded {uploaded} chunks to {COLLECTION_NAME}.")
