import re
import datetime

# ExpiryEngine like parsing
ticker_weekly_rx = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d{4,})(CE|PE)\.NFO$', re.IGNORECASE)
ticker_monthly_rx = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{4,})(CE|PE)\.NFO$', re.IGNORECASE)

def parse_expiry(ticker: str) -> datetime.date:
    # 1. Try weekly format
    m = ticker_weekly_rx.match(ticker)
    if m:
        day = int(m.group(1))
        month_str = m.group(2)
        year = int(m.group(3))
        # Format DDMMMYY
        date_str = f"{day:02d}{month_str}{year:02d}"
        return datetime.datetime.strptime(date_str, "%d%b%y").date()
    
    # 2. Try monthly format
    m = ticker_monthly_rx.match(ticker)
    if m:
        year = int(m.group(1))
        month_str = m.group(2)
        # Parse month name
        month_num = datetime.datetime.strptime(month_str, "%b").month
        # Monthly options expire on the last Thursday of the month
        full_year = 2000 + year
        import calendar
        last_day = calendar.monthrange(full_year, month_num)[1]
        dt = datetime.date(full_year, month_num, last_day)
        while dt.weekday() != 3: # 3 is Thursday
            dt -= datetime.timedelta(days=1)
        return dt
        
    return None

# Test cases
test_tickers = [
    "NIFTY10JAN1923900PE.NFO", # Weekly
    "NIFTY19JAN10050CE.NFO",   # Monthly (January 2019)
    "NIFTY19FEB10000CE.NFO",   # Monthly (February 2019)
    "NIFTY28MAR1911500CE.NFO", # Weekly
]

for t in test_tickers:
    res = parse_expiry(t)
    print(f"Ticker: {t:28s} | Resolved Expiry: {res}")
