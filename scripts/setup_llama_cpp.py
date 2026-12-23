"""Download a prebuilt llama.cpp server (only for KA_GENERATION_BACKEND=llama_cpp).

    python scripts/setup_llama_cpp.py

The release is pinned so that everyone runs the build this project was tested
with. On Linux or macOS, install llama.cpp with your package manager or from
its releases page and put ``llama-server`` on PATH.
"""

from __future__ import annotations

import io
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

LLAMA_CPP_RELEASE = "b13660"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INSTALL_DIR = PROJECT_ROOT / "tools" / "llama.cpp"


def main() -> int:
    if platform.system() != "Windows" or platform.machine().lower() not in ("amd64", "x86_64"):
        print("This script only fetches the Windows x64 CPU build.")
        print("See https://github.com/ggml-org/llama.cpp/releases")
        return 1
    if (INSTALL_DIR / "llama-server.exe").is_file():
        print(f"llama-server is already installed in {INSTALL_DIR}")
        return 0

    url = (
        "https://github.com/ggml-org/llama.cpp/releases/download/"
        f"{LLAMA_CPP_RELEASE}/llama-{LLAMA_CPP_RELEASE}-bin-win-cpu-x64.zip"
    )
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    archive.extractall(INSTALL_DIR)  # zipfile sanitizes member paths
    print(f"Installed to {INSTALL_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
