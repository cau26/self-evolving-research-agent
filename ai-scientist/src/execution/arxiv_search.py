"""Abstract-only ArxivAPIWrapper search with a killable process deadline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import urllib.parse
import urllib.request

from langchain_core.documents import Document

_OPENALEX_ARXIV_SOURCE_ID = "S4306400194"


def _reconstruct_abstract(inverted_index: object) -> str:
    """Rebuild plain text abstract from OpenAlex abstract_inverted_index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if isinstance(positions, list) and positions:
            max_pos = max(max_pos, max(p for p in positions if isinstance(p, int)))
    if max_pos < 0:
        return ""
    tokens = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and 0 <= pos <= max_pos:
                tokens[pos] = str(word)
    return " ".join(t for t in tokens if t).strip()


def _extract_arxiv_url(work: dict) -> str:
    """Return a canonical http(s)://arxiv.org/abs/... URL from an OpenAlex work."""
    for loc in work.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        url = str(loc.get("landing_page_url") or "").strip()
        if "arxiv.org/abs/" in url:
            return url
    doi = str(work.get("doi") or "").strip()
    if "10.48550/arxiv." in doi.lower():
        arxiv_id = doi.lower().split("10.48550/arxiv.", 1)[1].strip()
        if arxiv_id:
            return f"https://arxiv.org/abs/{arxiv_id}"
    return ""


def _search_openalex_arxiv(query: str, *, top_k: int) -> list[dict]:
    """Official OpenAlex API fallback filtered to arXiv source (abstracts only)."""
    params = urllib.parse.urlencode(
        {
            "search": query,
            "filter": f"locations.source.id:{_OPENALEX_ARXIV_SOURCE_ID}",
            "per-page": max(top_k * 3, 6),
        }
    )
    url = f"https://api.openalex.org/works?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ResearchAgentLoop/1.0 (academic-project)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    docs: list[dict] = []
    seen_urls: set[str] = set()
    for work in data.get("results") or []:
        if not isinstance(work, dict):
            continue
        arxiv_url = _extract_arxiv_url(work)
        if not arxiv_url or arxiv_url in seen_urls:
            continue
        abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
        title = str(work.get("title") or "").strip()
        content = (abstract or title)[:2000]
        if not content:
            continue
        authors = ", ".join(
            str((a.get("author") or {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:5]
            if isinstance(a, dict)
        )
        seen_urls.add(arxiv_url)
        docs.append(
            {
                "page_content": content,
                "metadata": {
                    "Entry ID": arxiv_url,
                    "Title": title,
                    "Authors": authors,
                    "Published": str(work.get("publication_date") or ""),
                    "source": "openalex_arxiv_fallback",
                },
            }
        )
        if len(docs) >= top_k:
            break
    return docs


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
    try:
        documents = wrapper.get_summaries_as_docs(args.query)
        payload = [
            {"page_content": doc.page_content[:2000], "metadata": doc.metadata}
            for doc in documents[:args.top_k]
        ]
    except Exception:
        payload = _search_openalex_arxiv(args.query, top_k=args.top_k)
    print(json.dumps(payload, default=str, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
