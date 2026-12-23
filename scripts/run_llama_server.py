"""Serve Google's QAT q4_0 build of Gemma 4 E2B IT with llama.cpp.

    python scripts/run_llama_server.py

Keep it running next to the backend when KA_GENERATION_BACKEND=llama_cpp.
Extra arguments are passed to llama-server, for example ``--threads 4``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.core.config import PROJECT_ROOT, get_settings  # noqa: E402

CONTEXT_TOKENS = 8192


def find_server() -> str | None:
    local = PROJECT_ROOT / "tools" / "llama.cpp" / "llama-server.exe"
    return str(local) if local.is_file() else shutil.which("llama-server")


def main() -> int:
    settings = get_settings()
    server = find_server()
    if not server:
        print("llama-server not found. Run: python scripts/setup_llama_cpp.py")
        return 1

    from huggingface_hub import hf_hub_download

    model = hf_hub_download(settings.gguf_repo_id, settings.gguf_model_file)
    mmproj = hf_hub_download(settings.gguf_repo_id, settings.gguf_mmproj_file)

    url = urlparse(settings.llama_server_url)
    command = [
        server,
        "--model", model,
        "--mmproj", mmproj,
        "--host", url.hostname or "127.0.0.1",
        "--port", str(url.port or 8080),
        "--ctx-size", str(CONTEXT_TOKENS),
        "--parallel", "1",
        "--reasoning", "off",  # thinking mode off: shorter, faster answers
        *sys.argv[1:],
    ]  # fmt: skip
    print(" ".join(command), flush=True)
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
