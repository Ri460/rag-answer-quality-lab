"""Paths and defaults. Every value here can be overridden by a CLI flag."""
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
SOURCES_CSV = DATA_DIR / "sources.csv"
CACHE_DIR = PROJECT_ROOT / "cache"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = PROJECT_ROOT / "eval"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

DEFAULT_CHUNK_WORDS = 180
DEFAULT_OVERLAP_WORDS = 40
DEFAULT_TOP_K = 5

# Small CPU model. About 500 chunks per second on a laptop.
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ChunkConfig:
    chunk_words: int = DEFAULT_CHUNK_WORDS
    overlap_words: int = DEFAULT_OVERLAP_WORDS

    def label(self) -> str:
        return f"{self.chunk_words}w-{self.overlap_words}o"
