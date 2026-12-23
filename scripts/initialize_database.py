"""Create the data directories, the SQLite schema and the Chroma collections.

    python scripts/initialize_database.py

The backend does this on start-up too; the script is for checking a setup.
It loads no model.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import get_settings  # noqa: E402
from backend.database.metadata_store import MetadataStore  # noqa: E402
from backend.database.vector_store import VectorStore  # noqa: E402


def main() -> None:
    settings = get_settings()
    settings.ensure_directories()
    MetadataStore(settings.sqlite_path)
    vectors = VectorStore(settings.chroma_dir, settings.embedding_dim)
    print(f"SQLite:  {settings.sqlite_path}")
    print(f"ChromaDB: {settings.chroma_dir} "
          f"(text vectors: {vectors.count('text')}, image vectors: {vectors.count('image')})")


if __name__ == "__main__":
    main()
