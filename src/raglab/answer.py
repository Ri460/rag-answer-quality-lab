"""Two answer backends.

extractive: copies the best matching sentences out of the retrieved chunks.
    Runs with no model, no API key and no network. This is the default and it
    is what the numbers in the README come from.

llm: sends the retrieved chunks to an OpenAI-compatible chat endpoint.
    Needs RAGLAB_LLM_BASE_URL, RAGLAB_LLM_MODEL and RAGLAB_LLM_API_KEY.
    Works with a local Ollama server or a free-tier provider. Not measured in
    this repo because no key was available where it was built.
"""
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

from .textutil import normalize, split_sentences, tokenize


@dataclass
class Answer:
    text: str
    backend: str
    citations: list = field(default_factory=list)


def _sentence_score(sentence, query_terms, query_numbers):
    terms = set(tokenize(sentence))
    if not terms:
        return 0.0
    overlap = len(terms & query_terms)
    score = overlap / max(1, len(query_terms))
    # A sentence that contains the number the question asks about is usually
    # the right one. Cheap signal, works better than it should.
    if query_numbers:
        hits = sum(1 for number in query_numbers if number in terms)
        score += 0.5 * hits / len(query_numbers)
    return score


class ExtractiveAnswerer:
    """Pick the sentences from the retrieved context that overlap the question most."""

    name = "extractive"

    def __init__(self, max_sentences=3):
        self.max_sentences = max_sentences

    def answer(self, question, hits):
        query_terms = set(tokenize(question))
        query_numbers = set(re.findall(r"\d+(?:\.\d+)?", question))

        candidates = []
        for rank, (chunk, _score) in enumerate(hits):
            for sentence in split_sentences(chunk.text):
                score = _sentence_score(sentence, query_terms, query_numbers)
                if score <= 0:
                    continue
                candidates.append((score, rank, sentence, chunk))

        if not candidates:
            return Answer(text="", backend=self.name, citations=[])

        candidates.sort(key=lambda item: (-item[0], item[1]))
        picked = []
        seen = set()
        for score, rank, sentence, chunk in candidates:
            key = normalize(sentence)[:120]
            if key in seen:
                continue
            seen.add(key)
            picked.append((rank, sentence, chunk))
            if len(picked) >= self.max_sentences:
                break

        picked.sort(key=lambda item: item[0])
        text = " ".join(sentence for _, sentence, _ in picked)
        citations = [
            {
                "doc_id": chunk.doc_id,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
            }
            for _, _, chunk in picked
        ]
        return Answer(text=text, backend=self.name, citations=citations)


class LLMAnswerer:
    """Ask an OpenAI-compatible chat model to answer from the retrieved context only."""

    name = "llm"

    def __init__(self, base_url=None, model=None, api_key=None, timeout=60):
        self.base_url = (base_url or os.environ.get("RAGLAB_LLM_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("RAGLAB_LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("RAGLAB_LLM_API_KEY", "")
        self.timeout = timeout
        if not self.base_url or not self.model:
            raise SystemExit(
                "llm backend needs RAGLAB_LLM_BASE_URL and RAGLAB_LLM_MODEL "
                "(for example http://localhost:11434/v1 and llama3.2:3b)"
            )

    def _prompt(self, question, hits):
        blocks = []
        for i, (chunk, _score) in enumerate(hits, start=1):
            blocks.append(
                f"[{i}] {chunk.doc_id} p.{chunk.page_start}-{chunk.page_end}\n{chunk.text}"
            )
        context = "\n\n".join(blocks)
        system = (
            "Answer using only the numbered passages. If the passages do not "
            "contain the answer, reply exactly: not in the provided context. "
            "Keep the answer under 60 words and cite passages like [1]."
        )
        user = f"Passages:\n\n{context}\n\nQuestion: {question}"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def answer(self, question, hits):
        payload = json.dumps(
            {
                "model": self.model,
                "messages": self._prompt(question, hits),
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"].strip()
        citations = [
            {
                "doc_id": chunk.doc_id,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
            }
            for chunk, _score in hits
        ]
        return Answer(text=text, backend=self.name, citations=citations)


def build_answerer(backend="extractive", **kwargs):
    if backend == "extractive":
        return ExtractiveAnswerer(**kwargs)
    if backend == "llm":
        return LLMAnswerer(**kwargs)
    raise ValueError(f"unknown answer backend: {backend}")
