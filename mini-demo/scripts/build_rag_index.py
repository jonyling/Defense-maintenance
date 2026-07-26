#!/usr/bin/env python3
"""Build offline RAG index from mock maintenance manuals."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MANUALS_DIR, RAG_INDEX_DIR
from src.rag.retriever import ManualRAG


def main():
    rag = ManualRAG()
    n = rag.build_from_manuals(MANUALS_DIR)
    path = rag.save(RAG_INDEX_DIR)
    print(f"Indexed {n} chunks → {path}")


if __name__ == "__main__":
    main()
