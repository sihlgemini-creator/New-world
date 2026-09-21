"""Retrieve relevant strategy-rule chunks from the Chroma vector store."""

from __future__ import annotations

from .. import runtime

# One similarity query per pipeline stage, plus full section pulls via metadata.
_STAGE_QUERIES = {
    "S1_S2_signal": "30m signal generation and 10m supertrend multi-timeframe confirmation",
    "S3_S4_options": "credit spread option leg selection premium strike gap compression",
    "S5_hawkeye": "hawkeye intensity filter standard bull bear thresholds",
    "S6_sizing": "kelly position sizing rolling win rate quantity",
    "S7_S8_risk": "exits profit target stop loss risk limits drawdown daily loss",
}


def rag_retrieve(state: dict) -> dict:
    retriever = runtime.get_retriever()
    retrieved: dict = {}
    try:
        for name, query in _STAGE_QUERIES.items():
            retrieved[name] = list(retriever.retrieve_rules(query, k=2))
    except Exception:
        # RAG is advisory; never break the cycle if the store is unreachable.
        retrieved = {}
    for section_id in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
        try:
            chunks = list(retriever.get_section(section_id))
        except Exception:
            chunks = []
        if chunks:
            retrieved[section_id] = chunks
    return {
        "retrieved_rules": retrieved,
        "decision_path": ["rag_retrieve"],
    }
