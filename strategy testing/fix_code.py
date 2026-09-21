from pathlib import Path

path = Path(r"E:\strategy testing\naked_ce_monthly_backtest.py")
lines = path.read_text().splitlines()

# Find end of load_spot function
end_spot = None
for i, line in enumerate(lines):
    if 'return df[["Open", "High", "Low", "Close", "Volume"]].copy()' in line:
        end_spot = i
        break

# Find the first '# OPTION DATA LOADING & PARSING' comment (the broken one)
first_opt = None
second_opt = None
for i, line in enumerate(lines):
    if '# OPTION DATA LOADING & PARSING' in line:
        if first_opt is None:
            first_opt = i
        else:
            second_opt = i
            break

if end_spot is None or first_opt is None or second_opt is None:
    raise RuntimeError("Could not find section markers")

# Build corrected middle section
middle = [
    "",
    "def get_spot_decision_close(spot_df: pd.DataFrame, d: date) -> Optional[pd.Series]:",
    '    """',
    "    Return the Close of the 9:45 AM candle on date d.",
    "    The 9:45 candle is the latest completed 15-minute candle before 10:00.",
    '    """',
    "    ts = datetime.combine(d, SPOT_DECISION_TIME)",
    "    if ts in spot_df.index:",
    "        return spot_df.loc[ts]",
    "    # Fallback: latest candle on date d before 10:00",
    "    idx = spot_df.index[(spot_df.index.date == np.datetime64(d)) & (spot_df.index.time <= SPOT_DECISION_TIME)]",
    "    if len(idx) == 0:",
    "        return None",
    "    return spot_df.loc[idx[-1]]",
]

# Keep VIX functions from between first_opt-? Actually VIX functions are between end_spot+1 and first_opt.
# The first_opt comment is right after vix_filter_passes. So keep lines from end_spot+1 to first_opt-1 inclusive (VIX section).
middle += [""] + lines[end_spot + 1:first_opt]

# Add proper option section header and _normalise_option_columns function
middle += [
    "",
    "# ---------------------------------------------------------------------------",
    "# OPTION DATA LOADING & PARSING",
    "# ---------------------------------------------------------------------------",
    "",
    "",
    "def _normalise_option_columns(df: pd.DataFrame) -> pd.DataFrame:",
    '    """Map common variants to canonical column names."""',
    "    mapping = {}",
    "    for c in df.columns:",
    "        key = str(c).strip().lower().replace(' ', '').replace('_', '')",
    "        if 'ticker' in key or 'symbol' in key:",
    "            mapping[c] = 'Ticker'",
    "        elif 'date' in key and 'time' not in key and 'datetime' not in key:",
    "            mapping[c] = 'Date'",
    "        elif 'time' in key and 'datetime' not in key:",
    "            mapping[c] = 'Time'",
    "        elif 'openinterest' in key or 'oi' == key:",
    "            mapping[c] = 'OpenInterest'",
    "        elif 'open' in key:",
    "            mapping[c] = 'Open'",
    "        elif 'high' in key:",
    "            mapping[c] = 'High'",
    "        elif 'low' in key:",
    "            mapping[c] = 'Low'",
    "        elif 'close' in key:",
    "            mapping[c] = 'Close'",
    "        elif 'volume' in key:",
    "            mapping[c] = 'Volume'",
    "    return df.rename(columns=mapping)",
]

new_lines = lines[:end_spot + 1] + middle + lines[second_opt + 1:]
path.write_text('\n'.join(new_lines) + '\n')
print('Fixed section. Lines before:', len(lines), 'after:', len(new_lines))
