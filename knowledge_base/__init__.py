# Knowledge Base Package
from knowledge_base.devdocs_loader import FULLSTACK_CATALOG, ingest_docset
from knowledge_base.official_loader import (
    APPROVED_SOURCES,
    build_dry_run_chunks,
    chunk_html_by_heading,
    upload_chunks_to_qdrant,
)
from knowledge_base.vector_store import COLLECTION_NAME, get_embeddings, get_qdrant_client, init_vector_store

__all__ = [
    "APPROVED_SOURCES",
    "COLLECTION_NAME",
    "FULLSTACK_CATALOG",
    "build_dry_run_chunks",
    "chunk_html_by_heading",
    "get_embeddings",
    "get_qdrant_client",
    "ingest_docset",
    "init_vector_store",
    "upload_chunks_to_qdrant",
]
