"""Dependency-injection registry: settings, market provider, RAG retriever, notifier.

Everything the graph needs at runtime lives here so tests can inject mock
providers directly via ``configure()`` without touching the environment.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Protocol

from .config import Settings, get_settings
from .market.provider import MarketDataProvider

logger = logging.getLogger(__name__)


class RuleRetriever(Protocol):
    """Minimal retriever interface used by nodes (duck-typed)."""

    def retrieve_rules(self, query: str, k: int = 3) -> list: ...

    def get_section(self, section_id: str) -> list: ...


_settings: Optional[Settings] = None
_provider: Optional[MarketDataProvider] = None
_retriever: Any = None
_rationale_fn: Any = None
_notifier: Any = None
_ignore_market_hours: bool = False


def configure(
    settings: Optional[Settings] = None,
    provider: Optional[MarketDataProvider] = None,
    retriever: Any = None,
    rationale_fn: Any = None,
    notifier: Any = None,
    ignore_market_hours: bool = False,
) -> None:
    """(Re)configure the runtime singletons. Called once by the entry point and by tests."""
    global _settings, _provider, _retriever, _rationale_fn, _notifier, _ignore_market_hours
    if settings is not None:
        _settings = settings
    if provider is not None:
        _provider = provider
    if retriever is not None:
        _retriever = retriever
    if rationale_fn is not None:
        _rationale_fn = rationale_fn
    if notifier is not None:
        _notifier = notifier
    _ignore_market_hours = ignore_market_hours


def reset_runtime() -> None:
    global _settings, _provider, _retriever, _rationale_fn, _notifier, _ignore_market_hours
    _settings = None
    _provider = None
    _retriever = None
    _rationale_fn = None
    _notifier = None
    _ignore_market_hours = False


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = get_settings()
    return _settings


def get_provider() -> MarketDataProvider:
    global _provider
    if _provider is None:
        from .market.mock import MockNiftyProvider

        _provider = MockNiftyProvider(get_settings().mock_scenario)
    return _provider


def get_retriever() -> RuleRetriever:
    global _retriever
    if _retriever is None:
        from .rag.store import get_retriever as _get_retriever

        _retriever = _get_retriever(get_settings().chroma_dir)
    return _retriever


def get_rationale_fn():
    global _rationale_fn
    if _rationale_fn is None:
        from .llm import get_rationale_fn as _get_rationale_fn

        _rationale_fn = _get_rationale_fn()
    return _rationale_fn


def get_notifier():
    """Telegram notifier built from settings; unconfigured instance is a no-op."""
    global _notifier
    if _notifier is None:
        from .notify.telegram import TelegramNotifier

        s = get_settings()
        _notifier = TelegramNotifier(s.telegram_bot_token, s.telegram_chat_id)
    return _notifier


def market_hours_ignored() -> bool:
    return _ignore_market_hours
