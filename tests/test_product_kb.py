"""Lightweight KB search tests."""

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import product_kb  # noqa: E402


def setup_function() -> None:
    product_kb.clear_kb_cache()


def test_search_returns_relevant_article() -> None:
    kb_path = _ROOT / "kb_by17may2026.json"
    hits = product_kb.search_product_kb("AI image credits pricing INR", json_path=kb_path, top_k=3)
    assert hits, "Expected at least one KB hit"
    assert any("credit" in h["title"].lower() for h in hits)


def test_empty_query_safe() -> None:
    kb_path = _ROOT / "kb_by17may2026.json"
    assert product_kb.search_product_kb("", json_path=kb_path) == []


def test_format_hits_stays_bounded() -> None:
    kb_path = _ROOT / "kb_by17may2026.json"
    hits = product_kb.search_product_kb("pricing plans AI credits gallery", json_path=kb_path, top_k=3)
    assert hits
    text = product_kb.format_hits_for_llm_context(hits, max_chars=2000)
    assert len(text) <= 2100
