#!/usr/bin/env python3
"""
Build Dhan Security ID map for the ETF symbols listed in etf_symbols.txt.

Downloads Dhan's compact instrument master CSV, filters for the NSE_EQ segment,
maps TradingSymbol -> SecurityId, and writes dhan_etf_security_map.json.
"""

import argparse
import json
import logging
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

CSV_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
DEFAULT_OUT = Path("./dhan_etf_daily_data/dhan_etf_security_map.json")
DEFAULT_LOG = Path("./dhan_etf_daily_data/dhan_daily_fetch.log")


def setup_logging(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_symbols(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    symbols = [line.strip() for line in lines if line.strip()]
    return list(dict.fromkeys(symbols))  # preserve order, drop duplicates


def build_map(symbols: list[str], csv_url: str) -> dict[str, dict]:
    logging.info("Downloading Dhan security master CSV from %s", csv_url)
    response = requests.get(csv_url, timeout=120)
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text), low_memory=False)
    required_cols = {"SEM_EXM_EXCH_ID", "SEM_SEGMENT", "SEM_INSTRUMENT_NAME",
                     "SEM_TRADING_SYMBOL", "SEM_SMST_SECURITY_ID"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Security master CSV missing columns: {missing_cols}")

    # NSE_EQ segment: EXCH_ID = NSE, SEGMENT = E
    nse_eq = df[
        (df["SEM_EXM_EXCH_ID"] == "NSE")
        & (df["SEM_SEGMENT"] == "E")
        & (df["SEM_INSTRUMENT_NAME"] == "EQUITY")
    ].copy()

    # Drop any duplicate trading-symbol rows; keep the first occurrence.
    nse_eq = nse_eq.drop_duplicates(subset=["SEM_TRADING_SYMBOL"], keep="first")

    all_map: dict[str, dict] = {}
    for _, row in nse_eq.iterrows():
        symbol = str(row["SEM_TRADING_SYMBOL"]).strip()
        security_id = str(int(row["SEM_SMST_SECURITY_ID"]))
        all_map[symbol] = {"id": security_id, "segment": "NSE_EQ"}

    security_map: dict[str, dict] = {}
    missing_symbols: list[str] = []
    for symbol in symbols:
        if symbol in all_map:
            security_map[symbol] = all_map[symbol]
        else:
            missing_symbols.append(symbol)

    return security_map, missing_symbols


def main():
    parser = argparse.ArgumentParser(
        description="Build Dhan Security ID map for ETF symbols."
    )
    parser.add_argument(
        "--symbols-file",
        default="etf_symbols.txt",
        help="File containing one trading symbol per line (default: etf_symbols.txt)",
    )
    parser.add_argument(
        "--csv-url",
        default=CSV_URL,
        help="URL of the Dhan security master CSV",
    )
    parser.add_argument(
        "--out-file",
        default=str(DEFAULT_OUT),
        help="Output JSON file path",
    )
    parser.add_argument(
        "--log-file",
        default=str(DEFAULT_LOG),
        help="Log file path",
    )
    args = parser.parse_args()

    symbols_file = Path(args.symbols_file)
    out_file = Path(args.out_file)
    setup_logging(Path(args.log_file))

    if not symbols_file.exists():
        logging.error("Symbols file not found: %s", symbols_file.resolve())
        sys.exit(1)

    symbols = load_symbols(symbols_file)
    logging.info("Loaded %d unique target symbols from %s", len(symbols), symbols_file)

    security_map, missing = build_map(symbols, args.csv_url)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(security_map, indent=2), encoding="utf-8")
    logging.info("Wrote %d symbol mappings to %s", len(security_map), out_file)

    if missing:
        missing_file = out_file.parent / "missing_symbols.txt"
        missing_file.write_text("\n".join(missing) + "\n", encoding="utf-8")
        logging.warning(
            "%d symbols were not found in the NSE_EQ master; see %s",
            len(missing),
            missing_file,
        )
        print(
            f"Warning: {len(missing)} symbols missing. "
            f"Details saved to {missing_file}",
            file=sys.stderr,
        )
    else:
        logging.info("All target symbols were mapped successfully.")

    print(f"Security map saved: {out_file} ({len(security_map)} symbols)")


if __name__ == "__main__":
    main()
