import datetime
import re
import pandas as pd
from typing import List, Set, Tuple, Optional
from engine.logger import get_logger

logger = get_logger()

class ExpiryEngine:
    def __init__(self):
        # Known holidays where expiry rolled to the previous day
        self.holidays = {
            datetime.date(2024, 4, 11): datetime.date(2024, 4, 10),
            datetime.date(2024, 8, 15): datetime.date(2024, 8, 14),
            datetime.date(2025, 4, 10): datetime.date(2025, 4, 9),
            datetime.date(2025, 5, 1): datetime.date(2025, 4, 30),
            datetime.date(2025, 10, 21): datetime.date(2025, 10, 20),
            # 2026 Holidays
            datetime.date(2026, 1, 26): datetime.date(2026, 1, 23), # Mon -> Fri
            datetime.date(2026, 3, 3): datetime.date(2026, 3, 2),   # Tue -> Mon
            datetime.date(2026, 3, 26): datetime.date(2026, 3, 25), # Thu -> Wed
            datetime.date(2026, 3, 31): datetime.date(2026, 3, 30), # Tue -> Mon
            datetime.date(2026, 4, 14): datetime.date(2026, 4, 13),
            datetime.date(2026, 5, 1): datetime.date(2026, 4, 30),
            datetime.date(2026, 5, 28): datetime.date(2026, 5, 27),
            datetime.date(2026, 6, 26): datetime.date(2026, 6, 25),
            datetime.date(2026, 9, 14): datetime.date(2026, 9, 11),
            datetime.date(2026, 10, 2): datetime.date(2026, 10, 1),
            datetime.date(2026, 10, 20): datetime.date(2026, 10, 19),
            datetime.date(2026, 11, 10): datetime.date(2026, 11, 9),
            datetime.date(2026, 11, 24): datetime.date(2026, 11, 23),
            datetime.date(2026, 12, 25): datetime.date(2026, 12, 24),
        }
        # Regex to parse Nifty tickers: e.g. NIFTY01FEB2419950PE.NFO
        self.ticker_rx = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d{4,})(CE|PE)\.NFO$', re.IGNORECASE)
        self.ticker_monthly_rx = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{4,})(CE|PE)\.NFO$', re.IGNORECASE)

    def get_expected_expiry_date(self, entry_date: datetime.date) -> datetime.date:
        """
        Calculates the expected weekly expiry date using weekday calculation and holiday mapping.
        Before 2025-09-01: Expiry on Thursdays (weekday = 3).
        After 2025-09-01: Expiry on Tuesdays (weekday = 1).
        """
        if entry_date <= datetime.date(2025, 9, 1):
            target_weekday = 3  # Thursday
            special_dist = 2    # Tue to Thu gap (roll window)
        else:
            target_weekday = 1  # Tuesday
            special_dist = 4    # Fri to Tue gap (roll window)

        weekday = entry_date.weekday()
        days_to_target = (target_weekday - weekday) % 7
        scheduled_expiry = entry_date + datetime.timedelta(days=days_to_target)
        
        # Apply holiday mapping if scheduled day is a holiday
        actual_expiry = self.holidays.get(scheduled_expiry, scheduled_expiry)
        
        dist = (actual_expiry - entry_date).days
        
        # Roll forward to the next week if actual expiry has already passed or is too close
        if dist < special_dist:
            next_scheduled = scheduled_expiry + datetime.timedelta(days=7)
            final_expiry = self.holidays.get(next_scheduled, next_scheduled)
        else:
            final_expiry = actual_expiry

        return final_expiry

    def parse_expiry_from_ticker(self, ticker: str) -> Optional[datetime.date]:
        """Parses the expiry date from a NIFTY ticker symbol (handles weekly and monthly formats)."""
        # 1. Try weekly format: NIFTY<DD><MMM><YY><STRIKE><CE/PE>.NFO
        m = self.ticker_rx.match(ticker)
        if m:
            day_str = m.group(1)
            month_str = m.group(2)
            year_str = m.group(3)
            try:
                date_str = f"{day_str}{month_str}{year_str}"
                return datetime.datetime.strptime(date_str, "%d%b%y").date()
            except ValueError:
                logger.warning(f"Failed to parse weekly expiry date from ticker parts: {day_str}-{month_str}-{year_str}")
                return None

        # 2. Try monthly format: NIFTY<YY><MMM><STRIKE><CE/PE>.NFO
        m = self.ticker_monthly_rx.match(ticker)
        if m:
            year_str = m.group(1)
            month_str = m.group(2)
            try:
                year = int(year_str)
                month_num = datetime.datetime.strptime(month_str, "%b").month
                full_year = 2000 + year
                
                # Monthly options expire on the last Thursday of the month
                import calendar
                last_day = calendar.monthrange(full_year, month_num)[1]
                dt = datetime.date(full_year, month_num, last_day)
                while dt.weekday() != 3:  # 3 is Thursday
                    dt -= datetime.timedelta(days=1)
                
                # Adjust for holidays if the last Thursday is a holiday
                return self.holidays.get(dt, dt)
            except ValueError:
                logger.warning(f"Failed to parse monthly expiry date from ticker parts: {year_str}-{month_str}")
                return None
                
        return None

    def extract_expiry_dates(self, df: pd.DataFrame) -> Set[datetime.date]:
        """Extracts the set of all unique expiry dates present in the options snapshot."""
        if df.empty or 'Ticker' not in df.columns:
            return set()

        expiries: Set[datetime.date] = set()
        tickers = df['Ticker'].unique()
        
        for ticker in tickers:
            expiry = self.parse_expiry_from_ticker(ticker)
            if expiry:
                expiries.add(expiry)
                
        return expiries

    def resolve_expiry(self, entry_date: datetime.date, df: pd.DataFrame, expected_dte: int = 0) -> Tuple[Optional[datetime.date], List[str]]:
        """
        Resolves the actual expiry date for the strategy entry date.
        Cross-references parsed expiries from the tickers with the formulaic logic.
        """
        logs = []
        actual_expiries_set = self.extract_expiry_dates(df)
        
        if not actual_expiries_set:
            msg = f"No valid Nifty expiries could be parsed from tickers in snapshot on {entry_date}."
            logger.error(msg)
            logs.append(msg)
            return None, logs

        sorted_expiries = sorted(list(actual_expiries_set))
        logs.append(f"Parsed {len(sorted_expiries)} unique expiries from snapshot tickers. Nearest 3: {[d.strftime('%Y-%m-%d') for d in sorted_expiries[:3]]}")

        # Filter expiries >= entry_date
        future_expiries = [d for d in sorted_expiries if d >= entry_date]
        if not future_expiries:
            msg = f"No future expiries found in snapshot that are >= entry date {entry_date}."
            logger.error(msg)
            logs.append(msg)
            return None, logs

        # Nearest weekly expiry is the first one
        nearest_expiry = future_expiries[0]
        logs.append(f"Nearest expiry resolved from data: {nearest_expiry}")

        # Calculate expected expiry via formula
        expected_expiry = self.get_expected_expiry_date(entry_date)
        logs.append(f"Formula-calculated expected expiry: {expected_expiry}")

        if nearest_expiry != expected_expiry:
            msg = f"Expiry mismatch! Data nearest: {nearest_expiry} | Formula expected: {expected_expiry}. Relying on actual data."
            logger.warning(msg)
            logs.append(msg)

        # Handle 0 DTE check
        if expected_dte == 0:
            if nearest_expiry == entry_date:
                logs.append(f"Success: Today ({entry_date}) is the weekly expiry date (0 DTE).")
            else:
                msg = f"0 DTE strategy check failed: Entry date {entry_date} is not the resolved expiry date {nearest_expiry}."
                logger.warning(msg)
                logs.append(msg)
                # We still return the nearest expiry so the strategy caller can decide how to handle it.

        return nearest_expiry, logs
