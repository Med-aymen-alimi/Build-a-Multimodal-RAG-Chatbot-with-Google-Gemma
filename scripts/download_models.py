"""Download the model files into the Hugging Face cache (see HF_HOME).

    python scripts/download_models.py                    # per your .env
    python scripts/download_models.py --backend llama_cpp

Optional: models are otherwise downloaded on first use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import get_settings  # noqa: E402  (sets HF_HOME first)


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("transformers", "llama_cpp"),
        default=settings.generation_backend,
        help="which generation files to fetch (default: KA_GENERATION_BACKEND)",
    )
    parser.add_argument("--skip-embedding", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download

    if not args.skip_embedding:
        print(f"Embedding model: {settings.embedding_model_id} (about 1.5 GB)")
        snapshot_download(settings.embedding_model_id)

    if args.backend == "transformers":
        print(f"Generation model: {settings.generation_model_id} (about 10.3 GB)")
        snapshot_download(settings.generation_model_id)
    else:
        print(f"Generation model: {settings.gguf_repo_id} (about 4.4 GB)")
        for filename in (settings.gguf_model_file, settings.gguf_mmproj_file):
            print(f"  {filename}")
            hf_hub_download(settings.gguf_repo_id, filename)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
