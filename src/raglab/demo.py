"""Web demo: ask a question, get the extractive answer and the passages behind it.

    uvicorn raglab.demo:app --app-dir src --host 0.0.0.0 --port $PORT

No API key and no model download. The default answerer copies the sentences
from the retrieved chunks that overlap the question most, which is the same
code path the eval harness measured. Set RAGLAB_LLM_BASE_URL, RAGLAB_LLM_MODEL
(and usually RAGLAB_LLM_API_KEY) to switch the answerer to any OpenAI-compatible
chat endpoint instead.
"""
import gzip
import json
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import config
from .answer import build_answerer
from .chunk import Chunk
from .compiled_index import CompiledBM25

WEB_DIR = config.PROJECT_ROOT / "web"
MAX_QUESTION_CHARS = 300
DEFAULT_K = 5

# A public demo needs a ceiling that is not a surprise. Small and in memory is
# enough for one free instance: 20 questions a minute and 240 an hour per client.
RATE_WINDOW_SECONDS = 60
RATE_MAX_PER_MINUTE = 20
RATE_MAX_PER_HOUR = 240


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int = Field(default=DEFAULT_K, ge=1, le=8)


class Engine:
    """Everything the demo needs, loaded once per process."""

    def __init__(self):
        started = time.perf_counter()
        index_dir = config.INDEX_DIR
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        label = meta["chunk_label"]

        chunks = []
        with gzip.open(index_dir / f"chunks_{label}.jsonl.gz", "rt", encoding="utf-8") as fh:
            for line in fh:
                chunks.append(Chunk(**json.loads(line)))
        self.chunks = chunks

        self.index = CompiledBM25(
            index_dir / f"bm25_{label}.npz",
            index_dir / f"terms_{label}.txt",
        )
        self.meta = meta
        self.documents = {d["doc_id"]: d for d in meta["documents"]}
        self.answerer = self._build_answerer()
        self.eval_summary = self._load_eval_summary()
        self.runs = self._load_runs()
        self.load_seconds = round(time.perf_counter() - started, 3)

    def _build_answerer(self):
        backend = os.environ.get("RAGLAB_ANSWERER", "").strip().lower()
        wants_llm = backend == "llm" or bool(
            os.environ.get("RAGLAB_LLM_BASE_URL") and os.environ.get("RAGLAB_LLM_MODEL")
        )
        if wants_llm:
            try:
                return build_answerer("llm")
            except (SystemExit, Exception) as exc:  # missing config should not take the demo down
                print(f"llm answerer unavailable ({exc}), using extractive", flush=True)
        return build_answerer("extractive")

    def _load_eval_summary(self):
        """The measured numbers for the run this demo serves, read from eval/results."""
        path = config.RESULTS_DIR / f"bm25_{self.meta['chunk_label']}_k{DEFAULT_K}.json"
        if not path.exists():
            return None
        result = json.loads(path.read_text(encoding="utf-8"))
        return {
            "questions": len(result["rows"]),
            "config": result["config"],
            "aggregate": result["aggregate"],
            "scorer_calibration": result.get("scorer_calibration"),
        }

    def _load_runs(self):
        """The five configurations in eval/results, for the table on the page."""
        runs = []
        for path in sorted(config.RESULTS_DIR.glob("*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            cfg, agg = result["config"], result["aggregate"]
            runs.append(
                {
                    "label": f"{cfg['retriever']}, {cfg['chunk_words']}w/{cfg['overlap_words']}o, k={cfg['k']}",
                    "retriever": cfg["retriever"],
                    "chunks": cfg["chunks"],
                    "hit@1": agg["hit@1"],
                    "hit@5": agg["hit@5"],
                    "mrr": agg["mrr"],
                    "faithfulness": agg["faithfulness"],
                    "key_fact_recall": agg["key_fact_recall"],
                    "served": (
                        cfg["retriever"] == "bm25"
                        and cfg["chunk_words"] == self.meta["chunk_words"]
                        and cfg["overlap_words"] == self.meta["overlap_words"]
                        and cfg["k"] == DEFAULT_K
                    ),
                }
            )
        return runs

    def ask(self, question, k=DEFAULT_K):
        started = time.perf_counter()
        hits = [(self.chunks[i], score) for i, score in self.index.search(question, k)]
        retrieve_ms = (time.perf_counter() - started) * 1000

        answer = self.answerer.answer(question, hits)

        cited = set()
        for citation in answer.citations:
            cited.add((citation["doc_id"], citation["page_start"]))

        passages = []
        for chunk, score in hits:
            doc = self.documents.get(chunk.doc_id, {})
            passages.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": doc.get("title", chunk.doc_id),
                    "url": doc.get("url", ""),
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "score": round(score, 3),
                    "cited": (chunk.doc_id, chunk.page_start) in cited,
                    "text": chunk.text,
                }
            )

        return {
            "question": question,
            "answer": {"text": answer.text, "backend": answer.backend},
            "citations": answer.citations,
            "passages": passages,
            "timing_ms": {
                "retrieve": round(retrieve_ms, 2),
                "total": round((time.perf_counter() - started) * 1000, 2),
            },
        }


_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = Engine()
    return _engine


def warm():
    """Build the index in the background so the first visitor does not wait for it."""
    try:
        get_engine()
        print(f"index ready in {_engine.load_seconds}s", flush=True)
    except Exception as exc:  # keep the process up so /api/health can report the failure
        print(f"index build failed: {exc}", flush=True)


threading.Thread(target=warm, daemon=True).start()

app = FastAPI(title="RAG Answer Quality Lab", docs_url="/api/docs", openapi_url="/api/openapi.json")

_hits = {}
_hits_lock = threading.Lock()


def _client_id(request):
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_rate(request):
    """Two windows per client: a burst limit and an hourly ceiling."""
    now = time.time()
    client = _client_id(request)
    with _hits_lock:
        stamps = [t for t in _hits.get(client, []) if now - t < 3600]
        minute = sum(1 for t in stamps if now - t < RATE_WINDOW_SECONDS)
        if minute >= RATE_MAX_PER_MINUTE or len(stamps) >= RATE_MAX_PER_HOUR:
            _hits[client] = stamps
            raise HTTPException(
                status_code=429,
                detail="Rate limit reached. This demo is a single free instance; try again in a minute.",
            )
        stamps.append(now)
        _hits[client] = stamps


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health():
    ready = _engine is not None
    return {
        "status": "ok" if ready else "warming",
        "ready": ready,
        "chunks": _engine.meta["chunks"] if ready else None,
        "load_seconds": _engine.load_seconds if ready else None,
    }


@app.get("/api/meta")
def meta():
    engine = get_engine()
    return {
        "title": "RAG Answer Quality Lab",
        "corpus": {
            "documents": len(engine.meta["documents"]),
            "pages": engine.meta["total_pages"],
            "words": engine.meta["total_words"],
            "chunks": engine.meta["chunks"],
            "terms": engine.meta["terms"],
        },
        "retriever": "bm25",
        "chunk_label": engine.meta["chunk_label"],
        "answerer": engine.answerer.name,
        "eval": engine.eval_summary,
        "runs": engine.runs,
        "examples": _examples(),
        "load_seconds": engine.load_seconds,
    }


# Short paraphrases of four questions from the labelled set. These four are
# here because BM25 puts the gold document first and the extractive answer
# lands on the point, which is not true of every question in the set.
EXAMPLES = [
    "What is the maximum password length verifiers should allow?",
    "How many steps are in the risk assessment process?",
    "What mechanism must a verifier use to limit failed login attempts?",
    "Which sanitization method resets storage media to a factory state?",
]


def _examples():
    return list(EXAMPLES)


@app.post("/api/ask")
def ask(payload: AskRequest, request: Request):
    check_rate(request)
    question = " ".join(payload.question.split())
    if not question:
        raise HTTPException(status_code=400, detail="Ask a question first.")
    try:
        engine = get_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Index not ready: {exc}") from exc
    return JSONResponse(engine.ask(question, payload.k))
