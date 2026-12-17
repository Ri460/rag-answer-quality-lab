"""Check that the web demo answers the labelled questions exactly like the eval run.

The demo loads a prebuilt index and its own retriever class, so the numbers in
the README only carry over if both produce the same ranking and the same
sentences. This script runs all 30 questions through the demo's code path and
compares every row against eval/results/bm25_180w-40o_k5.json.

    python scripts/verify_demo.py
"""
import json
import sys
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raglab import config  # noqa: E402
from raglab import evaluate as eval_mod  # noqa: E402
from raglab.demo import Engine  # noqa: E402


def main():
    engine = Engine()
    print(f"index loaded in {engine.load_seconds}s, answerer={engine.answerer.name}")

    baseline_path = config.RESULTS_DIR / "bm25_180w-40o_k5.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    expected = {row["id"]: row for row in baseline["rows"]}

    questions = [json.loads(line) for line in open(config.QUESTIONS_PATH, encoding="utf-8")]

    rows = []
    rank_mismatch = []
    answer_mismatch = []
    for row in questions:
        out = engine.ask(row["question"], k=5)
        # Rebuild the (chunk, score) pairs the app returned, so evaluate.py sees the same input.
        by_id = {c.chunk_id: c for c in engine.chunks}
        hits = [(by_id[p["chunk_id"]], p["score"]) for p in out["passages"]]
        answer = SimpleNamespace(text=out["answer"]["text"], citations=out["citations"])
        result = eval_mod.evaluate_question(row, hits, answer)
        result["context_sentences"] = eval_mod.context_sentences(hits)
        rows.append(result)

        base = expected[row["id"]]
        if result["retrieved_docs"] != base["retrieved_docs"]:
            rank_mismatch.append((row["id"], result["retrieved_docs"], base["retrieved_docs"]))
        if out["answer"]["text"] != base["answer"]:
            answer_mismatch.append(row["id"])

    aggregate = eval_mod.aggregate(rows)
    calibration = eval_mod.scorer_calibration(rows)
    for row in rows:
        row.pop("context_sentences", None)
    base_agg = baseline["aggregate"]

    print(f"\n{'metric':<20}{'demo':>10}{'eval file':>12}")
    for key in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr", "faithfulness", "mean_support", "key_fact_recall", "token_f1"):
        print(f"{key:<20}{aggregate[key]:>10}{base_agg[key]:>12}")
    print(f"{'calibration':<20}{calibration:>10}{baseline['scorer_calibration']:>12}")

    ok = True
    if aggregate != base_agg:
        ok = False
        print("\nAGGREGATE MISMATCH")
    if calibration != baseline["scorer_calibration"]:
        ok = False
        print("\nCALIBRATION MISMATCH")
    if rank_mismatch:
        ok = False
        print(f"\nranking differs on {len(rank_mismatch)} questions")
        for qid, got, want in rank_mismatch[:5]:
            print(f"  {qid}: got {got} want {want}")
    if answer_mismatch:
        ok = False
        print(f"\nanswer text differs on {len(answer_mismatch)} questions: {answer_mismatch}")

    print("\nPASS: the demo reproduces the eval run exactly" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
