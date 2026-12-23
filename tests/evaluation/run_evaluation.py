"""Evaluate retrieval and answering with the real models on the sample data.

    python tests/evaluation/run_evaluation.py                # retrieval only
    python tests/evaluation/run_evaluation.py --generate     # plus Gemma 4 answers

It builds a throwaway knowledge base in a temporary directory, so your own data
is not touched. With the llama_cpp backend, --generate needs llama-server
running. Results go to tests/evaluation/results/.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.core.config import get_settings  # noqa: E402  (sets HF_HOME first)
from backend.core.container import Container, build_container  # noqa: E402
from backend.core.exceptions import AppError  # noqa: E402
from tests.evaluation import metrics  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
RESULTS = ROOT / "tests" / "evaluation" / "results"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
DOCUMENT_SUFFIXES = {".pdf", ".txt", ".docx"}


def ingest(container: Container) -> dict:
    attempted, succeeded, seconds, errors = 0, 0, {}, {}

    def run(name, action):
        nonlocal attempted, succeeded
        attempted += 1
        started = time.perf_counter()
        try:
            action()
            succeeded += 1
        except AppError as error:
            errors[name] = error.message
        seconds[name] = round(time.perf_counter() - started, 2)
        print(f"  ingested {name} in {seconds[name]} s")

    service = container.ingestion
    for path in sorted(SAMPLES.iterdir()):
        data = path.read_bytes()
        if path.suffix in DOCUMENT_SUFFIXES:
            run(path.name, lambda p=path, d=data: service.ingest_document(p.name, d))
        elif path.suffix in IMAGE_SUFFIXES:
            run(path.name, lambda p=path, d=data: service.ingest_image(p.name, d))
    for entry in json.loads((SAMPLES / "context_entries.json").read_text(encoding="utf-8")):
        run(entry["title"], lambda e=entry: service.ingest_context(e["title"], e["text"]))
    return {
        "attempted": attempted,
        "succeeded": succeeded,
        "success_rate": round(succeeded / attempted, 3),
        "seconds_per_item": seconds,
        "errors": errors,
    }


def evaluate_retrieval(container: Container, questions: list[dict]) -> dict:
    """Rank quality without thresholds, then what the configured thresholds keep."""
    rows, latencies = [], []
    scores = {m: {"relevant": [], "irrelevant": []} for m in ("text", "image")}
    settings = container.settings
    floors = {"text": settings.text_score_threshold, "image": settings.image_score_threshold}
    container.retriever.retrieve("warm up", 1, 1)

    for question in questions:
        started = time.perf_counter()
        items = container.retriever.retrieve(
            question["question"], top_k_text=50, top_k_images=50, apply_thresholds=False
        )
        latencies.append(time.perf_counter() - started)
        relevant = question["relevant"]
        for item in items:
            ok = metrics.is_relevant(item.filename, item.page_number, relevant)
            scores[item.modality]["relevant" if ok else "irrelevant"].append(round(item.score, 4))

        row = {"id": question["id"], "category": question["category"]}
        kept = [
            i for i in (
                [x for x in items if x.modality == "text"][: settings.top_k_text]
                + [x for x in items if x.modality == "image"][: settings.top_k_images]
            )
            if i.score >= floors[i.modality]
        ]
        row["passed_threshold"] = [f"{i.filename}:{i.score:.3f}" for i in kept]
        if relevant:
            modality = "image" if question["category"] == "image" else "text"
            ranked = [(i.filename, i.page_number) for i in items if i.modality == modality]
            row.update(
                modality=modality,
                precision_at_1=metrics.precision_at_k(ranked, relevant, 1),
                precision_at_3=metrics.precision_at_k(ranked, relevant, 3),
                recall_at_1=metrics.recall_at_k(ranked, relevant, 1),
                recall_at_3=metrics.recall_at_k(ranked, relevant, 3),
                reciprocal_rank=metrics.reciprocal_rank(ranked, relevant),
                relevant_passed_threshold=any(
                    metrics.is_relevant(i.filename, i.page_number, relevant) for i in kept
                ),
            )
        rows.append(row)

    summary = {}
    for modality in ("text", "image"):
        subset = [r for r in rows if r.get("modality") == modality]
        summary[modality] = {"questions": len(subset)} | {
            key: metrics.average([float(r[key]) for r in subset])
            for key in (
                "precision_at_1", "precision_at_3", "recall_at_1", "recall_at_3",
                "reciprocal_rank", "relevant_passed_threshold",
            )
        }
    unanswerable = [r for r in rows if "modality" not in r]
    summary["unanswerable_with_nothing_retrieved"] = metrics.average(
        [float(not r["passed_threshold"]) for r in unanswerable]
    )
    summary["median_latency_s"] = metrics.middle(latencies)
    ranges = {
        modality: {
            label: {"n": len(v), "min": min(v), "max": max(v)} if v else None
            for label, v in groups.items()
        }
        for modality, groups in scores.items()
    }
    return {"summary": summary, "score_ranges": ranges, "questions": rows}


def evaluate_answers(container: Container, questions: list[dict]) -> dict:
    rows = []
    for question in questions:
        started = time.perf_counter()
        row = {"id": question["id"], "category": question["category"]}
        try:
            response = container.rag.chat(question["question"], "knowledge")
        except AppError as error:
            row["error"] = error.message
            rows.append(row)
            print(f"  {question['id']}: ERROR {error.message}")
            continue
        reply = response.assistant_message
        row.update(
            seconds=round(time.perf_counter() - started, 1),
            answer=reply.content,
            grounding=reply.grounding,
            used_model=response.used_model,
        )
        relevant = question["relevant"]
        if relevant:
            cited = [s for s in reply.sources if s.cited]
            row["keywords_present"] = metrics.keywords_present(reply.content, question["keywords"])
            row["cited_a_relevant_source"] = any(
                metrics.is_relevant(s.filename, s.page_number, relevant) for s in cited
            )
            row["citation_precision"] = (
                sum(metrics.is_relevant(s.filename, s.page_number, relevant) for s in cited)
                / len(cited)
                if cited
                else None
            )
            if question["category"] != "image":
                context = " ".join(
                    (container.metadata.get_chunk(s.chunk_id).text + f" {s.filename}")
                    for s in reply.sources if s.chunk_id
                )
                row["unsupported_numbers"] = metrics.unsupported_numbers(
                    reply.content, context, question["question"]
                )
        else:
            row["abstained"] = reply.grounding == "insufficient"
        rows.append(row)
        print(f"  {question['id']}: {row['seconds']} s, {reply.grounding}")

    done = [r for r in rows if "error" not in r]
    answerable = [r for r in done if "keywords_present" in r]
    numeric = [r for r in done if "unsupported_numbers" in r]
    model_times = [r["seconds"] for r in done if r["used_model"]]
    summary = {
        "answered_without_error": f"{len(done)}/{len(rows)}",
        "answer_relevance_keyword_proxy": metrics.average(
            [float(r["keywords_present"]) for r in answerable]
        ),
        "source_attribution_cited_relevant": metrics.average(
            [float(r["cited_a_relevant_source"]) for r in answerable]
        ),
        "citation_precision": metrics.average(
            [r["citation_precision"] for r in answerable if r["citation_precision"] is not None]
        ),
        "groundedness_numeric_support_proxy": metrics.average(
            [float(not r["unsupported_numbers"]) for r in numeric]
        ),
        "groundedness_semantic": "not evaluated",
        "abstention_on_unanswerable": metrics.average(
            [float(r["abstained"]) for r in done if "abstained" in r]
        ),
        "median_model_latency_s": metrics.middle(model_times),
        "max_model_latency_s": max(model_times, default=None),
    }
    return {"summary": summary, "questions": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="also evaluate Gemma 4 answers")
    args = parser.parse_args()
    questions = json.loads((Path(__file__).parent / "dataset.json").read_text("utf-8"))["questions"]
    base = get_settings()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        settings = base.model_copy(update={"data_dir": Path(temporary)})
        container = build_container(settings)
        report = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "machine": f"{platform.system()} {platform.release()}, {platform.processor()}",
            "embedding_model": settings.embedding_model_id,
            "generation_model": settings.generation_model_id,
            "generation_backend": settings.generation_backend,
            "settings": {
                key: getattr(settings, key)
                for key in (
                    "chunk_size", "chunk_overlap", "top_k_text", "top_k_images",
                    "text_score_threshold", "image_score_threshold", "temperature",
                    "embedding_dim",
                )
            },
        }
        print("Ingesting sample data…")
        report["ingestion"] = ingest(container)
        print("Evaluating retrieval…")
        report["retrieval"] = evaluate_retrieval(container, questions)
        if args.generate:
            print("Evaluating answers…")
            report["answers"] = evaluate_answers(container, questions)
        else:
            report["answers"] = "not evaluated (run with --generate)"

    RESULTS.mkdir(exist_ok=True)
    name = "full" if args.generate else "retrieval"
    path = RESULTS / f"{name}_{settings.generation_backend}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["retrieval"]["summary"], indent=2))
    print(json.dumps(report["retrieval"]["score_ranges"], indent=2))
    if args.generate:
        print(json.dumps(report["answers"]["summary"], indent=2))
    print(f"Written to {path}")


if __name__ == "__main__":
    main()
