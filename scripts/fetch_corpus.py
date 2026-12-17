"""Download the corpus listed in data/sources.csv into data/docs/.

The PDFs are committed already, so this is only needed if you delete them or
want to re-pull a fresh copy. It reads the URLs straight out of sources.csv so
there is no separate list to keep in sync.

    python scripts/fetch_corpus.py            # fetch anything missing
    python scripts/fetch_corpus.py --force    # re-download everything
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
SOURCES = ROOT / "data" / "sources.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    DOCS.mkdir(parents=True, exist_ok=True)
    with open(SOURCES, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    for row in rows:
        target = DOCS / row["file"]
        if target.exists() and not args.force:
            print(f"have     {target.name}")
            continue
        print(f"fetching {row['url']}")
        try:
            with urllib.request.urlopen(row["url"], timeout=120) as response:
                target.write_bytes(response.read())
        except Exception as exc:
            print(f"  failed: {exc}", file=sys.stderr)
    print(f"{len(rows)} sources listed")


if __name__ == "__main__":
    main()
