"""Fill the table placeholders in README.md from the files in eval/results/.

Run it after a new eval so the README numbers are always the numbers on disk.

    python scripts/build_readme.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
SUMMARY = ROOT / "cache" / "corpus_summary.json"
SOURCES = ROOT / "data" / "sources.csv"

ORDER = [
    "bm25_180w-40o_k5",
    "bm25_400w-80o_k5",
    "bm25_120w-30o_k5",
    "dense_180w-40o_k5",
    "hybrid_180w-40o_k5",
]
MAIN_RUN = "hybrid_180w-40o_k5"


def load_results():
    results = {}
    for path in RESULTS.glob("*.json"):
        results[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return results


def corpus_table():
    rows = ["| Document | Title | Pages | Words |", "|---|---|---|---|"]
    if SUMMARY.exists():
        data = json.loads(SUMMARY.read_text(encoding="utf-8"))
        for doc in data["documents"]:
            rows.append(
                f"| [{doc['doc_id']}]({doc['url']}) | {doc['title']} | {doc['pages']} | {doc['words']:,} |"
            )
        rows.append(
            f"| **total** | 25 documents | **{data['total_pages']}** | "
            f"**{sum(d['words'] for d in data['documents']):,}** |"
        )
    else:
        for line in SOURCES.read_text(encoding="utf-8").splitlines()[1:]:
            doc_id, title, url, _file = line.split(",")
            rows.append(f"| [{doc_id}]({url}) | {title} | | |")
    return "\n".join(rows)


def summary_table(results):
    header = (
        "| Run | Chunks | hit@1 | hit@3 | hit@5 | hit@10 | MRR | Faithfulness | "
        "Mean support | Key-fact recall | Token F1 | Calibration | Empty answers |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = [header]
    for name in ORDER:
        result = results.get(name)
        if not result:
            continue
        cfg, agg = result["config"], result["aggregate"]
        label = f"{cfg['retriever']}, {cfg['chunk_words']}w/{cfg['overlap_words']}o, k={cfg['k']}"
        lines.append(
            f"| {label} | {cfg['chunks']} | {agg['hit@1']} | {agg['hit@3']} | {agg['hit@5']} | "
            f"{agg['hit@10']} | {agg['mrr']} | {agg['faithfulness']} | {agg['mean_support']} | "
            f"{agg['key_fact_recall']} | {agg['token_f1']} | {result['scorer_calibration']} | "
            f"{agg['answers_empty']} |\n"
        )
    return "".join(lines)


def per_question_table(results):
    runs = [name for name in ORDER if name in results]
    head = "| # | Question | Gold doc | " + " | ".join(
        f"rank ({results[name]['config']['retriever']} {results[name]['config']['chunk_words']}w)"
        for name in runs
    ) + " |"
    lines = [head, "|" + "---|" * (3 + len(runs))]
    rows_by_id = {name: {row["id"]: row for row in results[name]["rows"]} for name in runs}
    for qid in rows_by_id[runs[0]]:
        first = rows_by_id[runs[0]][qid]
        cells = []
        for name in runs:
            rank = rows_by_id[name][qid]["first_gold_rank"]
            cells.append(str(rank) if rank else "miss")
        question = first["question"].replace("|", "/")
        lines.append(f"| {qid} | {question} | {first['gold_doc']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def answer_table(results):
    result = results.get(MAIN_RUN)
    if not result:
        return "(hybrid run missing)"
    lines = [
        "| # | Answer (trimmed) | Cited pages | Faithfulness | Key facts found |",
        "|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        answer = row["answer"].replace("|", "/")
        if len(answer) > 220:
            answer = answer[:217] + " ..."
        cites = ", ".join(
            f"{c['doc_id']} p.{c['page_start']}" for c in row["citations"][:3]
        )
        facts = f"{len(row['key_facts_found'])}/{len(row['key_facts_expected'])}"
        lines.append(f"| {row['id']} | {answer} | {cites} | {row['faithfulness']} | {facts} |")
    return "\n".join(lines)


def main():
    results = load_results()
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = text.replace("{{CORPUS_TABLE}}", corpus_table())
    text = text.replace("{{SUMMARY_TABLE}}", summary_table(results))
    text = text.replace("{{PER_QUESTION_TABLE}}", per_question_table(results))
    text = text.replace("{{ANSWER_TABLE}}", answer_table(results))
    readme.write_text(text, encoding="utf-8")
    print(f"README.md updated from {len(results)} result files")


if __name__ == "__main__":
    main()
