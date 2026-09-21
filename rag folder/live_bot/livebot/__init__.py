"""STGY live automation bot — intraday NIFTY credit-spread flow.

Implements the Section C2/C4/5.3 live flow:
2M candle closes -> completed-10M supertrend confirmation (with PENDING_ST
C1..C4 watch) -> immediate 3-point trigger arming (0.35d base / 0.15d hedge)
-> trigger fire -> 15M Hawkes gate -> Kelly sizing -> next 1M open boundary ->
Section 5.3 strike selection -> human-approved paper execution -> TP/SL /
opposite-signal / 15:15 IST exits.
"""

__version__ = "0.1.0"
