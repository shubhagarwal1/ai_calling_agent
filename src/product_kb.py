"""Local product knowledge base (kb_by17may2026.json) — indexed in memory for low-latency tool calls."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# Repo root-relative default (works from src/agent.py and Docker WORKDIR=/app).
_DEFAULT_JSON = Path(__file__).resolve().parent.parent / "kb_by17may2026.json"

_SPLIT_RE = re.compile(r"[^\w]+|\s+", re.UNICODE)
_STOP = frozenset(
    """
    the a an and or to of in on for as at by is are was were be been being this that these those
    i you we they it its with from into about over under how what when where why does do did can
    could should would will just me my our your
    """.split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _SPLIT_RE.split((text or "").lower()) if t and t not in _STOP]


@lru_cache(maxsize=8)
def _load_raw(path: str) -> tuple[dict[str, dict], tuple[str, ...]]:
    p = Path(path)
    rows: list = json.loads(p.read_text(encoding="utf-8"))
    latest_by_title: dict[str, dict] = {}
    for row in rows:
        title = (row.get("title") or "").strip()
        if not title:
            continue
        ts = row.get("updated_at") or row.get("created_at") or ""
        prev = latest_by_title.get(title)
        if prev is None or ts > (
            prev.get("updated_at") or prev.get("created_at") or ""
        ):
            latest_by_title[title] = row
    corpus = tuple(latest_by_title.keys())
    return latest_by_title, corpus


def _score(query: str, row: dict) -> float:
    qtoks = set(_tokens(query))
    if not qtoks:
        return 0.0
    title_tokens = set(_tokens(row.get("title") or ""))
    blob_tokens: set[str] = set()
    blob_tokens |= title_tokens
    blob_tokens.update(_tokens(row.get("summary") or ""))
    for kw in row.get("keywords") or []:
        blob_tokens.update(_tokens(str(kw)))
    blob_tokens.update(_tokens((row.get("detailed_content") or "")[:2000]))

    overlap = len(qtoks & blob_tokens)
    # Extra weight when multiple query tokens appear in title
    tin = len(qtoks & title_tokens)
    score = overlap * 2.0 + tin * 5.0
    ql = query.lower().strip()
    tl = (row.get("title") or "").lower()
    if len(ql) > 5 and ql in tl:
        score += 40.0
    return score


def search_product_kb(query: str, *, top_k: int = 4, json_path: Path | None = None) -> list[dict]:
    """Return top matching KB rows as plain dict slices (cheap scan; fine for tens of docs)."""

    path = json_path if json_path is not None else _DEFAULT_JSON
    if not path.exists():
        return []

    canon, _ = _load_raw(str(path.resolve()))
    scored: list[tuple[float, dict]] = []
    for row in canon.values():
        s = _score(query, row)
        if s > 0:
            scored.append((s, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    # If token overlap misses (typos / phrasing), fall back to substring scan
    if not scored and query.strip():
        qlow = query.lower()
        for row in canon.values():
            hay = (
                (row.get("title") or "")
                + (row.get("summary") or "")
                + " ".join(str(k) for k in (row.get("keywords") or []))
            ).lower()
            hits = sum(1 for w in qlow.split() if len(w) > 2 and w in hay)
            if hits > 0:
                scored.append((float(hits), row))
        scored.sort(key=lambda x: x[0], reverse=True)

    out: list[dict] = []
    for _, row in scored[: max(1, top_k)]:
        steps = row.get("troubleshooting_steps") or []
        excerpt = row.get("detailed_content") or ""
        excerpt = excerpt.replace("**", "")
        excerpt = excerpt[:1200]

        item = {
            "title": row.get("title", ""),
            "summary": row.get("summary") or "",
            "feature": row.get("feature") or "",
            "product_area": row.get("product_area") or "",
            "details_excerpt": excerpt.strip(),
            "troubleshooting_steps": steps[:6],
            "keywords": (row.get("keywords") or [])[:12],
        }
        out.append(item)
    return out


def clear_kb_cache() -> None:
    _load_raw.cache_clear()


def format_hits_for_llm_context(
    hits: list[dict],
    *,
    max_chars: int = 2200,
    max_summary_len: int = 320,
    max_excerpt_len: int = 380,
    max_troubleshoot_items: int = 2,
) -> str:
    """Compact block for a one-turn system message (voice: keep prompts small for latency)."""

    parts: list[str] = [
        "Samaro excerpts for this answer only — speak plainly; "
        "do not mention sources, KB, databases, tools, MCP, or research."
    ]
    for i, h in enumerate(hits, start=1):
        title = (h.get("title") or "").strip()
        summary = ((h.get("summary") or "").strip())[:max_summary_len]
        chunk = f"\n[{i}] {title}\n{summary}\n" if summary else f"\n[{i}] {title}\n"

        ts = h.get("troubleshooting_steps") or []
        if ts:
            steps = "; ".join(s.strip() for s in ts[:max_troubleshoot_items] if str(s).strip())
            if steps:
                chunk += "Fix: " + steps + "\n"

        excerpt = ((h.get("details_excerpt") or "").strip())[:max_excerpt_len]
        if excerpt:
            chunk += f"Detail: {excerpt}\n"
        parts.append(chunk)

    out = "\n".join(parts).strip()
    if len(out) > max_chars:
        return out[:max_chars] + "\n[…truncated]"
    return out
