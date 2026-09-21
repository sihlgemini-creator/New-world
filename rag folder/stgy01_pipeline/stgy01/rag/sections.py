"""Curated strategy-rule sections.

These are the AUTHORITATIVE rule texts used to seed the vector store, so tests
and demos never depend on the docx file. Section values resolve the internal
inconsistencies of the source document (see README "Design decisions").
"""

CURATED_SECTIONS: dict = {
    "S1": {
        "title": "S1 — Signal Generation",
        "text": (
            "S1 SIGNAL GENERATION: 30-minute timeframe on NIFTY 50 spot/futures. "
            "An advanced multi-indicator confluence on the 30m chart produces a BUY "
            "(bullish) or SELL (bearish) signal. The signal is HELD for validation — "
            "it is NOT acted on immediately. It proceeds to the S2 multi-timeframe "
            "confirmation layer."
        ),
    },
    "S2": {
        "title": "S2 — Multi-Timeframe Confirmation",
        "text": (
            "S2 MULTI-TIMEFRAME CONFIRMATION: 10-minute Supertrend with ATR period 10 "
            "and multiplier 3.0. Confirmation window = the current 10m candle plus 2 "
            "more candles (3 candles total, 30 minutes). A BUY signal is confirmed if "
            "and only if the 10m Supertrend is GREEN; a SELL signal is confirmed if "
            "and only if the 10m Supertrend is RED. If the window elapses with no "
            "confirmation the signal is DISCARDED."
        ),
    },
    "S3": {
        "title": "S3 — Option Leg Decider & Spread Compression",
        "text": (
            "S3 OPTION LEG DECIDER: BUY signal -> Put Credit Spread (sell Put at 0.50 "
            "delta, buy Put at 0.25 delta). SELL signal -> Call Credit Spread (sell Call "
            "at 0.50 delta, buy Call at 0.25 delta). SPREAD COMPRESSION WAIT, maximum 1 "
            "hour: record the initial spread value; the entry is triggered when the "
            "spread closes at least 10 points below the initial value (target = initial "
            "minus 10). If the spread has not compressed within 1 hour the signal is "
            "CANCELLED."
        ),
    },
    "S4": {
        "title": "S4 — Premium & Strike Gap",
        "text": (
            "S4 PREMIUM & STRIKE GAP: select the short strike with premium at or below "
            "Rs 85. Start with the long-leg strike 200 points away from the short "
            "strike; compute the spread value (short premium minus long premium). "
            "Spread value 37 to 45 -> accept. Spread value above 45 -> move ONE strike "
            "lower and recheck. Spread value below 37 -> increase the distance from 200 "
            "to 250 points and recheck."
        ),
    },
    "S5": {
        "title": "S5 — Hawkeye Intensity Filter",
        "text": (
            "S5 HAWKEYE INTENSITY FILTER. STANDARD trades: Intensity Score in 0..6 AND "
            "Hawkeye Intensity > 3.9 AND Normal Intensity > 0.28 -> pass. BULL_BEAR "
            "trades: Intensity Score in {0,1,2,3} AND 7.5 <= Hawkeye Intensity <= 10.0 "
            "-> pass. Any other combination -> reject."
        ),
    },
    "S6": {
        "title": "S6 — Position Sizing (Kelly / Rolling Win Rate)",
        "text": (
            "S6 POSITION SIZING based on the rolling win rate over the LAST 15 trades "
            "(authoritative window; the document's 25-trade figure is superseded). Win "
            "rate above 60% -> quantity 565. Win rate 37% to 60% -> quantity 265. Win "
            "rate below 35% -> quantity 125. The 35-37% gap is unspecified and treated "
            "as 125 (conservative). With no trade history the default quantity is 265."
        ),
    },
    "S7": {
        "title": "S7 — Exits",
        "text": (
            "S7 EXITS: profit target +0.30% on the credit spread value; hard stop "
            "-0.35% on the credit spread value; MIS square-off at 15:15 IST. Market "
            "hours are 09:15-15:30 IST."
        ),
    },
    "S8": {
        "title": "S8 — Risk Limits",
        "text": (
            "S8 RISK LIMITS: base capital Rs 4,00,000; daily maximum loss Rs 20,000; "
            "maximum drawdown 10% from peak equity; maximum 1 open position; capital "
            "utilization at most 50% of base capital in one trade. Additional documented "
            "assumptions: no new entries after 15:00 IST; halt after 3 consecutive "
            "losses."
        ),
    },
}
