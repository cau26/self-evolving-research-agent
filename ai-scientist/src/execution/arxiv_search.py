"""Abstract-only ArxivAPIWrapper search with a killable process deadline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from langchain_core.documents import Document


class ArxivSearch:
    """Bound the complete wrapper call, including library retries, to a deadline.

    A subprocess ensures that a timed-out HTTP call cannot keep a background
    thread (or the parent CLI) alive. No generated research code is executed.
    """

    def __init__(self, *, top_k: int = 3, timeout_seconds: float = 30.0) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 3:
            raise ValueError("top_k must be an integer between 1 and 3.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number.")
        self.top_k = top_k
        self.timeout_seconds = timeout_seconds

    def get_summaries_as_docs(self, query: str) -> list[Document]:
        command = [
            sys.executable, "-B", "-m", "src.execution.arxiv_search",
            "--top-k", str(self.top_k), "--", query,
        ]
        try:
            result = subprocess.run(
                command, cwd=Path(__file__).resolve().parents[2],
                capture_output=True, text=True, encoding="utf-8",
                timeout=self.timeout_seconds, check=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"arXiv search exceeded {self.timeout_seconds} seconds."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("arXiv search failed; no novelty decision was made.") from exc
        payload = json.loads(result.stdout)
        if not isinstance(payload, list):
            raise ValueError("arXiv worker returned an invalid document list.")
        return [Document(**document) for document in payload[:self.top_k]]


def main() -> int:
    """Internal worker entry point; the wrapper never downloads PDFs."""
    from langchain_community.utilities.arxiv import ArxivAPIWrapper

    parser = argparse.ArgumentParser(description="Internal abstract-only arXiv search worker")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    wrapper = ArxivAPIWrapper(
        top_k_results=args.top_k, load_max_docs=args.top_k,
        doc_content_chars_max=2000,
    )
    documents = wrapper.get_summaries_as_docs(args.query)
    print(json.dumps([
        {"page_content": doc.page_content[:2000], "metadata": doc.metadata}
        for doc in documents[:args.top_k]
    ], default=str, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
