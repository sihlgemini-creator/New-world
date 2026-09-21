"""
expiry_utils.py
---------------
Expiry calculation logic - copied DIRECTLY from the existing backtest engine.
DO NOT MODIFY this logic.
"""

import datetime
from datetime import timedelta
import pandas as pd


def get_expiry_date(entry_date):
    """
    Expiry Logic matching reference implementation:
    1. Thursday Regime (until Aug 30, 2025):
       - Tue, Wed, Thu -> Next Week's Thursday.
       - Fri, Mon -> This Week's Thursday.
    2. Tuesday Regime (from Sep 1, 2025):
       - Wed, Thu -> Upcoming Tuesday (same week).
       - Fri, Mon, Tue -> Next Week's Tuesday.
    3. Transition Point:
       - Aug 26 to Aug 30, 2025 -> Sep 2, 2025.
    4. Holiday Expiry Shift:
       - Falls back to the previous trading day if the expiry is a holiday.
    """
    holidays = {
        # 2024 Holidays
        datetime.date(2024, 4, 11): datetime.date(2024, 4, 10),
        datetime.date(2024, 8, 15): datetime.date(2024, 8, 14),
        # 2025 Holidays
        datetime.date(2025, 4, 10): datetime.date(2025, 4, 9),
        datetime.date(2025, 5, 1):  datetime.date(2025, 4, 30),
        datetime.date(2025, 10, 21): datetime.date(2025, 10, 20),
        # 2026 Holidays
        datetime.date(2026, 1, 26): datetime.date(2026, 1, 23),
        datetime.date(2026, 3, 3):  datetime.date(2026, 3, 2),
        datetime.date(2026, 3, 26): datetime.date(2026, 3, 25),
        datetime.date(2026, 3, 31): datetime.date(2026, 3, 30),
        datetime.date(2026, 4, 3):  datetime.date(2026, 4, 1),
        datetime.date(2026, 4, 14): datetime.date(2026, 4, 13),
        datetime.date(2026, 5, 1):  datetime.date(2026, 4, 30),
        datetime.date(2026, 5, 28): datetime.date(2026, 5, 27),
        datetime.date(2026, 6, 26): datetime.date(2026, 6, 25),
        datetime.date(2026, 9, 14): datetime.date(2026, 9, 11),
        datetime.date(2026, 10, 2): datetime.date(2026, 10, 1),
        datetime.date(2026, 10, 20): datetime.date(2026, 10, 19),
        datetime.date(2026, 11, 10): datetime.date(2026, 11, 9),
        datetime.date(2026, 11, 24): datetime.date(2026, 11, 23),
        datetime.date(2026, 12, 25): datetime.date(2026, 12, 24),
    }

    entry_date_only = entry_date.date() if isinstance(entry_date, (datetime.datetime, pd.Timestamp)) else entry_date

    # 1. Transition Override (Aug 26 - Aug 31, 2025)
    if datetime.date(2025, 8, 26) <= entry_date_only <= datetime.date(2025, 8, 31):
        target_expiry = datetime.date(2025, 9, 2)
        final_expiry = holidays.get(target_expiry, target_expiry)
        return final_expiry, False

    weekday = entry_date_only.weekday() # Mon=0, Tue=1, Wed=2, Thu=3, Fri=4, Sat=5, Sun=6

    if entry_date_only < datetime.date(2025, 9, 1):
        # Thursday Regime
        days_to_thu = (3 - weekday) % 7
        upcoming_thu = entry_date_only + timedelta(days=days_to_thu)
        if weekday in [1, 2, 3]: # Tue, Wed, Thu
            target_expiry = upcoming_thu + timedelta(days=7)
        else: # Fri, Sat, Sun, Mon
            target_expiry = upcoming_thu
    else:
        # Tuesday Regime
        days_to_tue = (1 - weekday) % 7
        upcoming_tue = entry_date_only + timedelta(days=days_to_tue)
        if weekday in [4, 5, 6, 0, 1]: # Fri, Sat, Sun, Mon, Tue
            target_expiry = upcoming_tue + timedelta(days=7)
        else: # Wed, Thu
            target_expiry = upcoming_tue

    # Apply holiday shifts
    final_expiry = holidays.get(target_expiry, target_expiry)
    return final_expiry, False


def format_expiry_for_algotest(expiry_date: datetime.date) -> str:
    """
    Returns expiry formatted as required for AlgoTest dropdown tab.
    Example: datetime.date(2020, 1, 2) → '02 JAN (8d)'
    AlgoTest shows expiry tabs like: '02 JAN (8d)', '09 JAN (15d)', etc.
    We return just 'DD MMM' for matching - the full label is dynamic.
    """
    return expiry_date.strftime('%d %b').upper()   # e.g. '02 JAN'
