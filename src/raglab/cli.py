"""Command line entry point.

    python -m raglab.cli ingest
    python -m raglab.cli ask "what does NIST say about password length"
    python -m raglab.cli eval --retriever hybrid --k 5
    python -m raglab.cli report
"""
import argparse
import json
import sys

from . import answer as answer_mod
from . import chunk as chunk_mod
from . import config
from . import evaluate as eval_mod
from . import index as index_mod
from . import ingest


def cmd_ingest(args):
    summary = ingest.build_corpus()
    print(f"documents: {len(summary['documents'])}")
    print(f"pages: {summary['total_pages']}")
    print(f"pages with almost no text: {summary['low_text_pages']}")
    for doc in summary["documents"]:
        print(f"  {doc['doc_id']:<16} {doc['pages']:>4}p {doc['words']:>7}w  {doc['title'][:60]}")


def _retrieve(question, retriever, chunk_words, overlap, k):
    chunks = chunk_mod.load_chunks(chunk_words, overlap)
    label = config.ChunkConfig(chunk_words, overlap).label()
    index = index_mod.build_index(retriever, chunks, label)
    hits = [(chunks[i], score) for i, score in index.search(question, k)]
    return hits


def cmd_ask(args):
    hits = _retrieve(args.question, args.retriever, args.chunk_words, args.overlap, args.k)
    answerer = answer_mod.build_answerer(args.answerer)
    answer = answerer.answer(args.question, hits)
    print(f"Q: {args.question}\n")
    print(f"A: {answer.text}\n")
    for citation in answer.citations:
        print(f"   source: {citation['doc_id']} p.{citation['page_start']}-{citation['page_end']}")
    print("\nretrieved:")
    for chunk, score in hits:
        print(f"  {score:7.3f}  {chunk.chunk_id}  p.{chunk.page_start}-{chunk.page_end}  {chunk.text[:90]}...")


def cmd_eval(args):
    questions = eval_mod.load_questions(args.questions)
    chunks = chunk_mod.load_chunks(args.chunk_words, args.overlap)
    label = config.ChunkConfig(args.chunk_words, args.overlap).label()
    index = index_mod.build_index(args.retriever, chunks, label)
    answerer = answer_mod.build_answerer(args.answerer)

    rows = []
    for row in questions:
        hits = [(chunks[i], score) for i, score in index.search(row["question"], args.k)]
        answer = answerer.answer(row["question"], hits)
        result = eval_mod.evaluate_question(row, hits, answer)
        result["context_sentences"] = eval_mod.context_sentences(hits)
        rows.append(result)

    calibration = eval_mod.scorer_calibration(rows)
    for row in rows:
        row.pop("context_sentences", None)

    result = {
        "config": {
            "retriever": args.retriever,
            "chunk_words": args.chunk_words,
            "overlap_words": args.overlap,
            "k": args.k,
            "answerer": answerer.name,
            "chunks": len(chunks),
            "documents": len({c.doc_id for c in chunks}),
        },
        "aggregate": eval_mod.aggregate(rows),
        "scorer_calibration": calibration,
        "rows": rows,
    }

    out_path = args.out
    if out_path is None:
        out_path = config.RESULTS_DIR / f"{args.retriever}_{label}_k{args.k}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result["aggregate"], indent=2))
    print(f"scorer calibration: {calibration}")
    print(f"written to {out_path}")
    for row in rows:
        if row["hit@5"] == 0:
            print(f"  miss {row['id']}: {row['question'][:70]}")


def cmd_report(args):
    """Render the README tables straight from the result files."""
    files = sorted(config.RESULTS_DIR.glob("*.json"))
    if not files:
        raise SystemExit("no result files yet, run eval first")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    print(render_summary_table(results))
    if args.per_question_for:
        for result in results:
            label = result_label(result)
            if label == args.per_question_for:
                print()
                print(render_per_question_table(result))


def result_label(result):
    cfg = result["config"]
    return f"{cfg['retriever']} {cfg['chunk_words']}w/{cfg['overlap_words']}o k={cfg['k']}"


def render_summary_table(results):
    header = (
        "| Run | Chunks | hit@1 | hit@3 | hit@5 | hit@10 | MRR | Faithfulness | "
        "Mean support | Key-fact recall | Token F1 | Calibration |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = [header]
    for result in results:
        agg = result["aggregate"]
        cfg = result["config"]
        lines.append(
            f"| {result_label(result)} | {cfg['chunks']} | {agg['hit@1']} | {agg['hit@3']} | "
            f"{agg['hit@5']} | {agg['hit@10']} | {agg['mrr']} | {agg['faithfulness']} | "
            f"{agg['mean_support']} | {agg['key_fact_recall']} | {agg['token_f1']} | "
            f"{result['scorer_calibration']} |\n"
        )
    return "".join(lines)


def render_per_question_table(result):
    lines = [
        "| # | Question | Gold doc | Retrieved at 5 | Rank | Faithful | Key facts |\n",
        "|---|---|---|---|---|---|---|\n",
    ]
    for row in result["rows"]:
        docs = ", ".join(row["retrieved_docs"][:5])
        rank = row["first_gold_rank"] if row["first_gold_rank"] is not None else "miss"
        facts = f"{len(row['key_facts_found'])}/{len(row['key_facts_expected'])}"
        question = row["question"].replace("|", "/")
        lines.append(
            f"| {row['id']} | {question} | {row['gold_doc']} | {docs} | {rank} | "
            f"{row['faithfulness']} | {facts} |\n"
        )
    return "".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="raglab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="extract text from data/docs into cache/").set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ask.add_argument("--chunk-words", type=int, default=config.DEFAULT_CHUNK_WORDS)
    ask.add_argument("--overlap", type=int, default=config.DEFAULT_OVERLAP_WORDS)
    ask.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    ask.add_argument("--answerer", default="extractive", choices=["extractive", "llm"])
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="run the labelled question set")
    ev.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ev.add_argument("--chunk-words", type=int, default=config.DEFAULT_CHUNK_WORDS)
    ev.add_argument("--overlap", type=int, default=config.DEFAULT_OVERLAP_WORDS)
    ev.add_argument("--k", type=int, default=config.DEFAULT_TOP_K)
    ev.add_argument("--answerer", default="extractive", choices=["extractive", "llm"])
    ev.add_argument("--questions", default=str(config.QUESTIONS_PATH))
    ev.add_argument("--out", default=None)
    ev.set_defaults(func=cmd_eval)

    rep = sub.add_parser("report", help="print markdown tables from eval/results")
    rep.add_argument("--per-question-for", default=None)
    rep.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
