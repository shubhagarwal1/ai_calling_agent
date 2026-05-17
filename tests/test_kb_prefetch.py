"""Tests for product KB prefetch heuristics in agent."""

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import agent as agent_module  # noqa: E402


def test_prefetch_triggers_for_samaro() -> None:
    assert agent_module._should_prefetch_product_kb("I'm here to understand about Samaro")
    assert agent_module._should_prefetch_product_kb("What is samaro?")


def test_prefetch_livekit_without_samaro_suppressed() -> None:
    assert not agent_module._should_prefetch_product_kb("How do I use LiveKit agents?")


def test_prefetch_livekit_and_samaro_still_true() -> None:
    assert agent_module._should_prefetch_product_kb("Samaro integration with LiveKit room")


def test_prefetch_generic_greeting_false() -> None:
    assert not agent_module._should_prefetch_product_kb("Hey what's up?")


def test_normalize_kb_query_samara_typo() -> None:
    assert "Samaro" in agent_module._normalize_kb_query("pricing of samara")


def test_prefetch_typo_triggers_via_pricing_keyword() -> None:
    assert agent_module._should_prefetch_product_kb("pricing of Samara")
