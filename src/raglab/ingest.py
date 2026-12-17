"""Read the PDFs, clean the text a little, keep the page numbers.

Every later stage can say where a passage came from because this stage keeps
(doc_id, page) attached to the text.
"""
import csv
import json
import re
from pathlib import Path

from . import config

_PAGE_NUMBER_RE = re.compile(r"^[\s\-]*(\d{1,4}|[ivxlc]{1,6})[\s\-]*$")


def read_pdf_pages(pdf_path):
    """One string per page. Blank pages come back as empty strings."""
    # Imported here so that importing raglab.chunk (the web demo does, for the
    # Chunk type) does not require pypdf. Only PDF extraction needs it.
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def clean_page(text):
    """Drop hyphen breaks and page-number-only lines, then collapse spacing."""
    text = text.replace("\u00ad", "")
    # "informa-\ntion" -> "information"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _PAGE_NUMBER_RE.match(stripped):
            continue
        lines.append(re.sub(r"\s+", " ", stripped))
    return "\n".join(lines)


def running_lines(pages, share=0.4):
    """Lines that repeat on many pages are usually headers, footers or the doc id."""
    counts = {}
    for page in pages:
        for line in set(page.splitlines()):
            if len(line) <= 120:
                counts[line] = counts.get(line, 0) + 1
    if len(pages) < 5:
        return set()
    threshold = max(3, int(len(pages) * share))
    return {line for line, n in counts.items() if n >= threshold}


def clean_document(pages):
    cleaned = [clean_page(p) for p in pages]
    boiler = running_lines(cleaned)
    if not boiler:
        return cleaned
    out = []
    for page in cleaned:
        kept = [ln for ln in page.splitlines() if ln not in boiler]
        out.append("\n".join(kept))
    return out


def guess_title(pages, pdf_path):
    """Prefer the PDF's own title metadata, then the first real line of page one."""
    try:
        from pypdf import PdfReader

        meta = PdfReader(str(pdf_path)).metadata or {}
        title = (meta.get("/Title") or "").strip()
        if len(title) > 8:
            return re.sub(r"\s+", " ", title)
    except Exception:
        pass
    if pages:
        for line in pages[0].splitlines():
            line = line.strip()
            if len(line) > 8 and not line.lower().startswith(("nist", "special publication")):
                return line
    return pdf_path.stem


def load_sources():
    """doc_id -> row from data/sources.csv."""
    rows = {}
    if not config.SOURCES_CSV.exists():
        return rows
    with open(config.SOURCES_CSV, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[row["doc_id"]] = row
    return rows


def build_corpus(docs_dir=None, out_path=None):
    """Extract every PDF in docs_dir into cache/pages.jsonl and return a summary."""
    docs_dir = docs_dir or config.DOCS_DIR
    out_path = out_path or (config.CACHE_DIR / "pages.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sources = load_sources()

    summary = {"documents": [], "total_pages": 0, "low_text_pages": 0}
    with open(out_path, "w", encoding="utf-8") as out:
        for pdf_path in sorted(docs_dir.glob("*.pdf")):
            doc_id = pdf_path.stem
            raw_pages = read_pdf_pages(pdf_path)
            pages = clean_document(raw_pages)
            meta = sources.get(doc_id, {})
            title = meta.get("title") or guess_title(pages, pdf_path)
            url = meta.get("url", "")
            low = sum(1 for p in pages if len(p.split()) < 20)
            summary["low_text_pages"] += low
            summary["total_pages"] += len(pages)
            summary["documents"].append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "url": url,
                    "pages": len(pages),
                    "words": sum(len(p.split()) for p in pages),
                    "low_text_pages": low,
                }
            )
            for page_no, text in enumerate(pages, start=1):
                if not text.strip():
                    continue
                out.write(
                    json.dumps(
                        {"doc_id": doc_id, "page": page_no, "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    (config.CACHE_DIR / "corpus_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def read_pages(path=None):
    """doc_id -> list of page texts, in page order."""
    path = path or (config.CACHE_DIR / "pages.jsonl")
    pages = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            pages.setdefault(row["doc_id"], []).append((row["page"], row["text"]))
    return {
        doc_id: [text for _, text in sorted(rows, key=lambda r: r[0])]
        for doc_id, rows in pages.items()
    }
