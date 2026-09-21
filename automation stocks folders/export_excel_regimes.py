from __future__ import annotations

import os
import sys
import pickle
import logging
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "hmm_cache_proper"
EXCEL_INPUT = PROJECT_ROOT / "models code" / "Dev Final Equity.xlsx"
EXCEL_OUTPUT = PROJECT_ROOT / "Dev_Final_Equity_HMM_Enriched.xlsx"

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("FastExcelEnricher")


def load_cache(symbol: str, tf: str, W: int):
    cache_file = CACHE_DIR / f"hmm_cache_{symbol}_{tf}_W{W}.pkl"
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, 'rb') as f:
            df = pickle.load(f)
        return df
    except Exception:
        return None


def get_regime_at_time(cache_df: pd.DataFrame, entry_time: pd.Timestamp) -> str:
    if cache_df is None or cache_df.empty:
        return "UNKNOWN"
    
    if entry_time.tzinfo is not None:
        entry_time = entry_time.tz_localize(None)
    
    idx = cache_df.index.searchsorted(entry_time, side='right') - 1
    if idx < 0:
        return "UNKNOWN"
    
    return str(cache_df.iloc[idx]['regime'])


def main():
    log.info("Loading Excel file: %s", EXCEL_INPUT)
    df_trades = pd.read_excel(EXCEL_INPUT, sheet_name="Trades")
    log.info("Loaded %d trades", len(df_trades))
    
    df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Time'])
    
    symbols = df_trades['Stock'].dropna().astype(str).str.strip().unique().tolist()
    cache_store = {}
    
    for sym in symbols:
        cache_store[(sym, "30m")] = load_cache(sym, "30m", 250)
        cache_store[(sym, "1h")] = load_cache(sym, "1h", 500)
        
    log.info("Matching cached HMM regimes to trade entry times...")
    
    regimes_30m = []
    regimes_1h = []
    
    for idx, row in df_trades.iterrows():
        sym = str(row['Stock']).strip()
        entry_time = row['Entry Time']
        
        reg_30m = get_regime_at_time(cache_store.get((sym, "30m")), entry_time)
        reg_1h = get_regime_at_time(cache_store.get((sym, "1h")), entry_time)
        
        regimes_30m.append(reg_30m)
        regimes_1h.append(reg_1h)
        
    df_trades['Regime_30m_W250'] = regimes_30m
    df_trades['Regime_1h_W500'] = regimes_1h
    
    log.info("Saving enriched file via pandas to: %s", EXCEL_OUTPUT)
    
    # Save directly via pandas ExcelWriter (blazing fast)
    with pd.ExcelWriter(EXCEL_OUTPUT, engine="openpyxl") as writer:
        df_trades.to_excel(writer, sheet_name="Trades", index=False)
        
    log.info("SUCCESSFULLY SAVED: %s", EXCEL_OUTPUT)


if __name__ == "__main__":
    main()
