"""Cut documents into overlapping word windows.

A chunk never crosses a document boundary. Each one remembers the page it
starts on and the page it ends on so answers can cite a page range.
"""
import json
from dataclasses import asdict, dataclass

from . import config
from .ingest import read_pages


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    page_start: int
    page_end: int
    text: str


def chunk_document(doc_id, pages, chunk_words, overlap_words):
    """pages: list of page strings. Returns a list of Chunk."""
    tokens = []
    for page_no, text in enumerate(pages, start=1):
        for word in text.split():
            tokens.append((word, page_no))

    step = max(1, chunk_words - overlap_words)
    chunks = []
    start = 0
    index = 0
    while start < len(tokens):
        window = tokens[start : start + chunk_words]
        if len(window) >= 20:
            text = " ".join(word for word, _ in window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{index:04d}",
                    doc_id=doc_id,
                    index=index,
                    page_start=window[0][1],
                    page_end=window[-1][1],
                    text=text,
                )
            )
            index += 1
        if start + chunk_words >= len(tokens):
            break
        start += step
    return chunks


def build_chunks(chunk_words=None, overlap_words=None, out_path=None):
    """Chunk the whole corpus and write it to cache/chunks_<label>.jsonl."""
    cfg = config.ChunkConfig(
        chunk_words=chunk_words or config.DEFAULT_CHUNK_WORDS,
        overlap_words=overlap_words or config.DEFAULT_OVERLAP_WORDS,
    )
    pages = read_pages()
    chunks = []
    for doc_id in sorted(pages):
        chunks.extend(chunk_document(doc_id, pages[doc_id], cfg.chunk_words, cfg.overlap_words))

    out_path = out_path or (config.CACHE_DIR / f"chunks_{cfg.label()}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return chunks


def load_chunks(chunk_words=None, overlap_words=None):
    cfg = config.ChunkConfig(
        chunk_words=chunk_words or config.DEFAULT_CHUNK_WORDS,
        overlap_words=overlap_words or config.DEFAULT_OVERLAP_WORDS,
    )
    path = config.CACHE_DIR / f"chunks_{cfg.label()}.jsonl"
    if not path.exists():
        return build_chunks(cfg.chunk_words, cfg.overlap_words, path)
    chunks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            chunks.append(Chunk(**json.loads(line)))
    return chunks
