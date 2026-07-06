"""Codebase RAG: structure-aware chunking, indexing, and retrieval.

Scans a target directory for Python files, chunks each by top-level
function/class using the ``ast`` module, embeds the chunks with ChromaDB's
built-in local embedding function (onnx MiniLM — no API key, works offline),
and stores them in a persistent collection. ``query_codebase`` returns the
top-K most relevant chunks for a natural-language bug description.
"""
from __future__ import annotations

import ast
import os
from typing import List

import chromadb
from chromadb.utils import embedding_functions

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Local, no-API-key embedding function (all-MiniLM-L6-v2 via onnx). Downloaded
# once on first use, then fully offline.
_embedding_fn = embedding_functions.DefaultEmbeddingFunction()


def chunk_python_file(path: str, root_dir: str) -> List[dict]:
    """Chunk a single Python file into one entry per top-level def/class.

    Methods stay bundled inside their class chunk (no double-chunking), keeping
    whole-class edits coherent. If the file can't be parsed (syntax error), the
    whole file becomes a single chunk so indexing never crashes.
    """
    relpath = os.path.relpath(path, root_dir)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            source = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Skipping unreadable file %s: %s", relpath, exc)
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        logger.warning("Could not parse %s (%s); indexing as a single chunk.", relpath, exc)
        return [
            {
                "file": relpath,
                "name": os.path.basename(path),
                "type": "module",
                "code": source,
                "lineno": 1,
            }
        ]

    chunks: List[dict] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            segment = ast.get_source_segment(source, node)
            if not segment:
                continue
            chunk_type = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append(
                {
                    "file": relpath,
                    "name": node.name,
                    "type": chunk_type,
                    "code": segment,
                    "lineno": node.lineno,
                }
            )

    # If a file has only module-level code (no top-level defs/classes), keep it
    # as a single chunk so nothing is silently dropped from the index.
    if not chunks and source.strip():
        chunks.append(
            {
                "file": relpath,
                "name": os.path.basename(path),
                "type": "module",
                "code": source,
                "lineno": 1,
            }
        )

    return chunks


def _scan_python_files(root_dir: str) -> List[str]:
    """Recursively collect ``.py`` files under ``root_dir`` (skip caches)."""
    files: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Prune common noise directories in place.
        dirnames[:] = [d for d in dirnames if d not in {"__pycache__", ".git", ".venv"}]
        for name in filenames:
            if name.endswith(".py"):
                files.append(os.path.join(dirpath, name))
    return sorted(files)


def build_index(
    test_bed_dir: str | None = None,
    persist_dir: str | None = None,
) -> chromadb.Collection:
    """Rebuild the codebase index from scratch and return the collection.

    Drops any existing collection first (idempotent refresh — simplest correct
    approach for a small codebase, avoids stale chunks).
    """
    test_bed_dir = test_bed_dir or settings.test_bed_dir
    persist_dir = persist_dir or settings.chroma_persist_dir

    client = chromadb.PersistentClient(path=persist_dir)

    # Drop-and-recreate so re-runs never carry stale chunks.
    try:
        client.delete_collection(settings.chroma_collection_name)
    except Exception:
        pass  # Collection didn't exist yet — fine.

    collection = client.create_collection(
        name=settings.chroma_collection_name,
        embedding_function=_embedding_fn,
    )

    files = _scan_python_files(test_bed_dir)
    logger.info("Indexing %d Python file(s) under %s", len(files), test_bed_dir)

    documents: List[str] = []
    metadatas: List[dict] = []
    ids: List[str] = []
    for path in files:
        for chunk in chunk_python_file(path, test_bed_dir):
            chunk_id = f"{chunk['file']}::{chunk['name']}::{chunk['lineno']}"
            documents.append(chunk["code"])
            metadatas.append(
                {
                    "file": chunk["file"],
                    "name": chunk["name"],
                    "type": chunk["type"],
                    "lineno": chunk["lineno"],
                }
            )
            ids.append(chunk_id)

    if documents:
        collection.add(documents=documents, metadatas=metadatas, ids=ids)
        logger.info("Indexed %d code chunk(s).", len(documents))
    else:
        logger.warning("No code chunks found to index under %s", test_bed_dir)

    return collection


def query_codebase(
    query_text: str,
    persist_dir: str | None = None,
    top_k: int | None = None,
) -> List[dict]:
    """Return the top-K most relevant code chunks for ``query_text``.

    Each result dict has: file, name, type, lineno, code, score (1 - distance).
    """
    persist_dir = persist_dir or settings.chroma_persist_dir
    top_k = top_k or settings.retrieval_top_k

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(
        name=settings.chroma_collection_name,
        embedding_function=_embedding_fn,
    )

    result = collection.query(query_texts=[query_text], n_results=top_k)

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    snippets: List[dict] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        snippets.append(
            {
                "file": meta.get("file"),
                "name": meta.get("name"),
                "type": meta.get("type"),
                "lineno": meta.get("lineno"),
                "code": doc,
                "score": round(1.0 - float(dist), 4),
            }
        )
    return snippets
