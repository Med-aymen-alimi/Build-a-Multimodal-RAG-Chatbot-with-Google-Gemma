"""Load data/samples into the knowledge base through the running backend.

    python scripts/ingest_sample_data.py [--url http://127.0.0.1:8000]

It goes through the HTTP API so that only one process writes to the databases.
Exit code 1 if any item fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
ENDPOINTS = {
    ".pdf": "documents",
    ".txt": "documents",
    ".docx": "documents",
    ".png": "images",
    ".jpg": "images",
    ".webp": "images",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if not SAMPLES.is_dir():
        print("No sample data. Run: python scripts/generate_sample_data.py")
        return 1

    failures = 0
    with httpx.Client(base_url=args.url, timeout=900) as client:
        for path in sorted(SAMPLES.iterdir()):
            kind = ENDPOINTS.get(path.suffix.lower())
            if not kind:
                continue
            response = client.post(
                f"/api/{kind}/upload", files={"file": (path.name, path.read_bytes())}
            )
            failures += _report(path.name, response)
        for entry in json.loads((SAMPLES / "context_entries.json").read_text(encoding="utf-8")):
            failures += _report(entry["title"], client.post("/api/context", json=entry))
        print("Knowledge base:", client.get("/api/knowledge-base/stats").json())
    return 1 if failures else 0


def _report(name: str, response: httpx.Response) -> int:
    if response.status_code == 201:
        print(f"  indexed   {name}")
        return 0
    if response.status_code == 409:
        print(f"  skipped   {name} (already indexed)")
        return 0
    print(f"  FAILED    {name}: {response.status_code} {response.text[:300]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
