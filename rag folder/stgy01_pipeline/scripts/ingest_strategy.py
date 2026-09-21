"""Build the Chroma vector store for STGY-01 strategy rules.

Always ingests the curated authoritative sections from ``stgy01.rag.sections``;
best-effort adds paragraphs from the source docx when it is reachable.
Idempotent: recreates the collection on every run.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgy01.config import get_settings  # noqa: E402
from stgy01.rag.store import get_collection, recreate_collection  # noqa: E402

DOCX_PATH = get_settings().project_root.parent / "NIFTY_Algo_Strategy_Draft_v1 (2).docx"


def ingest_docx(collection) -> int:
    try:
        import docx
    except ImportError:
        print("python-docx not installed; skipping docx extraction.")
        return 0
    if not DOCX_PATH.exists():
        print(f"docx not found at {DOCX_PATH}; skipping docx extraction.")
        return 0
    try:
        document = docx.Document(str(DOCX_PATH))
    except Exception as exc:
        print(f"docx read failed ({exc}); skipping docx extraction.")
        return 0
    ids, docs, metas = [], [], []
    for i, para in enumerate(document.paragraphs):
        text = para.text.strip()
        if len(text) < 40:
            continue
        ids.append(f"DOC:{i}")
        docs.append(text)
        metas.append({"section": "DOC", "title": f"docx paragraph {i}", "source": "docx"})
    if docs:
        collection.add(ids=ids, documents=docs, metadatas=metas)
    return len(docs)


def main() -> None:
    settings = get_settings()
    n = recreate_collection(settings.chroma_dir)
    print(f"ingested {n} curated rule chunks into '{settings.chroma_dir}' (collection stgy01_rules)")
    n_docx = ingest_docx(get_collection(settings.chroma_dir))
    if n_docx:
        print(f"ingested {n_docx} docx paragraphs (source=docx)")
    total = get_collection(settings.chroma_dir).count()
    print(f"total chunks: {total}")


if __name__ == "__main__":
    main()
