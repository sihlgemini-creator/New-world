"""LLM rationale generation.

DESIGN DECISION (see README): the deterministic rule engine in the nodes makes
every PASS/FAIL/HALT decision. The LLM only *augments* each decision with a
human-readable rationale derived from the retrieved rule chunks and the live
facts. Without an OPENAI_API_KEY a deterministic template fallback is used, so
the pipeline always runs offline.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable

from .config import get_settings

logger = logging.getLogger(__name__)


class DeterministicRationale:
    """Template-based rationale generator (no external calls, same interface)."""

    def invoke(self, prompt: str) -> str:
        facts: dict = {}
        try:
            payload = prompt.split("FACTS:", 1)[1].strip()
            facts = json.loads(payload)
        except Exception:
            pass
        node = facts.get("node", "pipeline")
        decision = facts.get("decision", "UNKNOWN")
        lines = [
            f"[{node}] Decision: {decision}.",
            "Rule basis: decisions are taken by the deterministic STGY-01 rule engine; "
            "this rationale augments the audit record.",
        ]
        extras = {k: v for k, v in facts.items() if k not in ("node", "decision")}
        if extras:
            rendered = ", ".join(f"{k}={v}" for k, v in extras.items())
            lines.append(f"Live facts considered: {rendered}.")
        return " ".join(lines)


def get_rationale_fn() -> Callable[[str], str]:
    """Return a callable(prompt: str) -> str for rationale generation."""
    settings = get_settings()
    if settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        kwargs: dict = {"model": settings.llm_model, "api_key": settings.openai_api_key}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        llm = ChatOpenAI(**kwargs)
        logger.info("Using ChatOpenAI (%s) for rationale generation.", settings.llm_model)
        return lambda prompt: llm.invoke(prompt).content
    logger.warning(
        "OPENAI_API_KEY not set — using DeterministicRationale fallback (no external calls)."
    )
    return DeterministicRationale().invoke


def make_rationale(node_name: str, rule_chunks: list, facts: dict[str, Any]) -> str:
    """Build the prompt and invoke the configured rationale generator."""
    from .runtime import get_rationale_fn

    chunks_text = "\n".join(f"- {c}" for c in rule_chunks) if rule_chunks else "- (none retrieved)"
    prompt = (
        f"You are the rationale engine for the STGY-01 monitoring pipeline node '{node_name}'. "
        "Given the strategy rule excerpts and the live facts below, write ONE concise sentence "
        "explaining the decision that the deterministic rule engine already made. "
        "Do not invent new rules.\n\n"
        f"RULE CHUNKS:\n{chunks_text}\n\n"
        f"FACTS: {json.dumps({'node': node_name, **facts}, default=str)}"
    )
    try:
        return get_rationale_fn()(prompt)
    except Exception as exc:  # never let the LLM break the pipeline
        logger.error("Rationale generation failed: %s", exc)
        return f"[{node_name}] rationale unavailable: {exc}"
