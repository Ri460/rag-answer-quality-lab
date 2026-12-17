"""Build the deployable index artifacts the web demo loads at boot.

The demo does not parse PDFs at runtime. This script does that work once,
offline, and writes three files into data/index/:

    chunks_180w-40o.jsonl.gz   the chunk texts, page ranges and doc ids
    bm25_180w-40o.npz          the inverted index in flat arrays
    meta.json                  corpus summary, chunk config, build stamp

The scoring formula is the same one src/raglab/index.py uses; only the data
layout changes, from a dict of Python lists to arrays that load in a second.

Run from the project root:

    python scripts/build_web_index.py            # everything
    python scripts/build_web_index.py --extract  # only the PDF extraction
    python scripts/build_web_index.py --assemble # only chunks + index
"""
import argparse
import gzip
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raglab import chunk as chunk_mod  # noqa: E402
from raglab import config, ingest  # noqa: E402
from raglab.index import BM25Index  # noqa: E402

PAGES_DIR = config.CACHE_DIR / "pages"
OUT_DIR = config.DATA_DIR / "index"


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def extract(docs_dir=None, limit_seconds=None):
    """Extract every PDF to cache/pages/<doc_id>.json. Resumable: skips done docs."""
    docs_dir = docs_dir or config.DOCS_DIR
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    sources = ingest.load_sources()
    started = time.time()
    done = 0
    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        doc_id = pdf_path.stem
        out = PAGES_DIR / f"{doc_id}.json"
        if out.exists():
            continue
        if limit_seconds and time.time() - started > limit_seconds:
            print(f"stopping after {done} documents, {time.time() - started:.0f}s")
            return False
        t0 = time.time()
        pages = ingest.clean_document(ingest.read_pdf_pages(pdf_path))
        meta = sources.get(doc_id, {})
        record = {
            "doc_id": doc_id,
            "title": meta.get("title") or ingest.guess_title(pages, pdf_path),
            "url": meta.get("url", ""),
            "pages": pages,
        }
        out.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        done += 1
        print(
            f"  {doc_id:<16} {len(pages):>4}p {time.time() - t0:6.1f}s "
            f"rss={rss_mb():.0f}MB",
            flush=True,
        )
    return True


def assemble():
    """Write pages.jsonl, chunks and the flat BM25 index into data/index/."""
    records = []
    for path in sorted(PAGES_DIR.glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        raise SystemExit("no extracted pages yet, run --extract first")

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pages_path = config.CACHE_DIR / "pages.jsonl"
    with open(pages_path, "w", encoding="utf-8") as fh:
        for record in records:
            for page_no, text in enumerate(record["pages"], start=1):
                if text.strip():
                    fh.write(
                        json.dumps(
                            {"doc_id": record["doc_id"], "page": page_no, "text": text},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    t0 = time.time()
    chunks = chunk_mod.build_chunks()
    label = config.ChunkConfig().label()
    print(f"chunks: {len(chunks)} in {time.time() - t0:.1f}s")

    t0 = time.time()
    index = BM25Index([c.text for c in chunks])
    print(f"bm25: {len(index.postings)} terms in {time.time() - t0:.1f}s rss={rss_mb():.0f}MB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks_out = OUT_DIR / f"chunks_{label}.jsonl.gz"
    with gzip.open(chunks_out, "wt", encoding="utf-8", compresslevel=9) as fh:
        for c in chunks:
            fh.write(
                json.dumps(
                    {
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "index": c.index,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                        "text": c.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    terms = sorted(index.postings)
    term_ids = {term: i for i, term in enumerate(terms)}
    nnz = sum(len(p) for p in index.postings.values())
    post_doc = np.empty(nnz, dtype=np.int32)
    post_tf = np.empty(nnz, dtype=np.float64)
    offsets = np.zeros(len(terms) + 1, dtype=np.int64)
    cursor = 0
    for i, term in enumerate(terms):
        plist = index.postings[term]
        offsets[i] = cursor
        for doc_idx, tf in plist:
            post_doc[cursor] = doc_idx
            post_tf[cursor] = tf
            cursor += 1
    offsets[len(terms)] = cursor

    np.savez_compressed(
        OUT_DIR / f"bm25_{label}.npz",
        post_doc=post_doc,
        post_tf=post_tf,
        offsets=offsets,
        idf=np.array([index.idf[t] for t in terms], dtype=np.float64),
        doc_len=np.array(index.doc_len, dtype=np.int32),
        avg_len=np.float64(index.avg_len),
        k1=np.float64(index.k1),
        b=np.float64(index.b),
    )
    (OUT_DIR / f"terms_{label}.txt").write_text("\n".join(terms), encoding="utf-8")

    documents = [
        {
            "doc_id": r["doc_id"],
            "title": r["title"],
            "url": r["url"],
            "pages": len(r["pages"]),
            "words": sum(len(p.split()) for p in r["pages"]),
        }
        for r in records
    ]
    meta = {
        "chunk_label": label,
        "chunk_words": config.DEFAULT_CHUNK_WORDS,
        "overlap_words": config.DEFAULT_OVERLAP_WORDS,
        "documents": documents,
        "total_pages": sum(d["pages"] for d in documents),
        "total_words": sum(d["words"] for d in documents),
        "chunks": len(chunks),
        "terms": len(terms),
        "postings": int(nnz),
        "avg_chunk_len": round(index.avg_len, 4),
        "k1": index.k1,
        "b": index.b,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for path in sorted(OUT_DIR.iterdir()):
        print(f"  {path.name:<28} {path.stat().st_size / 1e6:6.2f} MB")
    print(f"documents={len(documents)} pages={meta['total_pages']} words={meta['total_words']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--limit-seconds", type=float, default=None)
    args = parser.parse_args(argv)

    do_extract = args.extract or not args.assemble
    do_assemble = args.assemble or not args.extract

    if do_extract:
        finished = extract(limit_seconds=args.limit_seconds)
        if not finished:
            return 2
    if do_assemble:
        assemble()
    return 0


if __name__ == "__main__":
    sys.exit(main())
