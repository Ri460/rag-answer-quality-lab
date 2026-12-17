#!/usr/bin/env bash
# Runs every configuration reported in the README. Dense runs need
# requirements-dense.txt; the first one embeds the corpus and is slow.
set -e
export PYTHONPATH=src

python -m raglab.cli ingest
python -m raglab.cli eval --retriever bm25 --chunk-words 180 --overlap 40 --k 5
python -m raglab.cli eval --retriever bm25 --chunk-words 400 --overlap 80 --k 5
python -m raglab.cli eval --retriever bm25 --chunk-words 120 --overlap 30 --k 5
python -m raglab.cli eval --retriever dense --chunk-words 180 --overlap 40 --k 5
python -m raglab.cli eval --retriever hybrid --chunk-words 180 --overlap 40 --k 5
python -m raglab.cli report
