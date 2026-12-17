"""Retrieval hit-rate and answer faithfulness, plus two smaller checks.

Hit-rate: did a chunk from the gold document appear in the top k?
Faithfulness: for each sentence of the answer, how much of it is backed by a
    single sentence in the context the model was shown. A sentence counts as
    supported when at least 60% of its content words appear in one context
    sentence. This is a word-overlap proxy for entailment, not a judge model.
Key-fact recall: did the answer contain the strings a correct answer has to
    contain (a number, a name, a defined term)?
Token F1: overlap with a written gold answer, for reference.
"""
import json
import re

from .textutil import normalize, split_sentences, tokenize

SUPPORT_THRESHOLD = 0.6


def context_sentences(hits):
    sentences = []
    for chunk, _score in hits:
        sentences.extend(split_sentences(chunk.text))
    return sentences


def sentence_support(sentence, context):
    """Share of the sentence's content words found in its best matching context sentence."""
    claim_terms = set(tokenize(sentence))
    if not claim_terms:
        return 1.0
    best = 0.0
    for candidate in context:
        overlap = len(claim_terms & set(tokenize(candidate))) / len(claim_terms)
        if overlap > best:
            best = overlap
            if best >= 0.999:
                break
    return best


def faithfulness(answer_text, context, threshold=SUPPORT_THRESHOLD):
    """Return (supported share, mean support, per sentence detail)."""
    sentences = split_sentences(answer_text)
    if not sentences:
        return 0.0, 0.0, []
    detail = []
    for sentence in sentences:
        support = sentence_support(sentence, context)
        detail.append({"sentence": sentence, "support": round(support, 3)})
    supported = sum(1 for row in detail if row["support"] >= threshold) / len(detail)
    mean_support = sum(row["support"] for row in detail) / len(detail)
    return supported, mean_support, detail


def contains_fact(answer_text, fact):
    """Whole-word, case-insensitive containment. Numbers must not match inside longer numbers."""
    text = normalize(answer_text)
    fact = normalize(fact)
    if re.fullmatch(r"[\d\.\-,%]+", fact):
        pattern = r"(?<![\d.])" + re.escape(fact) + r"(?![\d])"
    else:
        pattern = r"\b" + re.escape(fact) + r"\b"
    return re.search(pattern, text) is not None


def token_f1(answer_text, gold_text):
    answer_tokens = tokenize(answer_text)
    gold_tokens = tokenize(gold_text)
    if not answer_tokens or not gold_tokens:
        return 0.0
    common = {}
    for token in answer_tokens:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in gold_tokens:
        if common.get(token, 0) > 0:
            common[token] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(answer_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def retrieval_metrics(ranked_doc_ids, gold_doc):
    """ranked_doc_ids: doc ids in rank order, deduplicated. Returns hit@k and rank."""
    metrics = {}
    for k in (1, 3, 5, 10):
        metrics[f"hit@{k}"] = int(gold_doc in ranked_doc_ids[:k])
    first = None
    for position, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id == gold_doc:
            first = position
            break
    metrics["first_gold_rank"] = first
    metrics["mrr"] = 0.0 if first is None else 1.0 / first
    return metrics


def evaluate_question(question_row, hits, answer, context=None):
    """One row of the per-question table."""
    context = context if context is not None else context_sentences(hits)
    ranked_docs = []
    for chunk, _score in hits:
        if chunk.doc_id not in ranked_docs:
            ranked_docs.append(chunk.doc_id)

    row = {
        "id": question_row["id"],
        "question": question_row["question"],
        "gold_doc": question_row["gold_doc"],
        "gold_answer": question_row.get("gold_answer", ""),
        "retrieved_docs": ranked_docs,
        "answer": answer.text,
        "citations": answer.citations,
    }
    row.update(retrieval_metrics(ranked_docs, question_row["gold_doc"]))

    supported, mean_support, detail = faithfulness(answer.text, context)
    row["faithfulness"] = round(supported, 3)
    row["mean_support"] = round(mean_support, 3)
    row["sentence_support"] = detail

    facts = question_row.get("key_facts", [])
    hits_found = [fact for fact in facts if contains_fact(answer.text, fact)]
    row["key_facts_expected"] = facts
    row["key_facts_found"] = hits_found
    row["key_fact_recall"] = round(len(hits_found) / len(facts), 3) if facts else None

    row["token_f1"] = round(token_f1(answer.text, row["gold_answer"]), 3) if row["gold_answer"] else None
    return row


def aggregate(rows):
    """Means over questions. Missing values are skipped, not counted as zero."""
    def mean(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 3) if values else None

    return {
        "questions": len(rows),
        "hit@1": mean([r["hit@1"] for r in rows]),
        "hit@3": mean([r["hit@3"] for r in rows]),
        "hit@5": mean([r["hit@5"] for r in rows]),
        "hit@10": mean([r["hit@10"] for r in rows]),
        "mrr": mean([r["mrr"] for r in rows]),
        "faithfulness": mean([r["faithfulness"] for r in rows]),
        "mean_support": mean([r["mean_support"] for r in rows]),
        "key_fact_recall": mean([r["key_fact_recall"] for r in rows]),
        "token_f1": mean([r["token_f1"] for r in rows]),
        "answers_empty": sum(1 for r in rows if not r["answer"].strip()),
    }


def scorer_calibration(rows):
    """Score each answer against the context of the next question.

    A faithful answer to question A should not be supported by question B's
    context. If it still scores high, the faithfulness check is too loose to
    trust, and every number above it is suspect.
    """
    if len(rows) < 2:
        return None
    scores = []
    for i, row in enumerate(rows):
        other = rows[(i + 1) % len(rows)]
        supported, _mean, _detail = faithfulness(row["answer"], other["context_sentences"])
        scores.append(supported)
    return round(sum(scores) / len(scores), 3)


def load_questions(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
