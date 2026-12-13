#!/usr/bin/env python3
"""What-if analysis of the NOV2026 monthly cycle (expiry Tue 24-Nov-2026).

Spot data ends 06-Nov-2026 and option data ends 16-Nov-2026, so this cycle
cannot complete in the main backtest. This script runs the cycle with the
exact same rules (9:45 spot decision, 9:59:59 selection, 10:00 execution,
ATM-trigger buyback + next-day re-entry, premium <= 130, ~3% OTM) and marks
the final open position to market at the last available option print.
"""
from datetime import date, datetime, time
import pandas as pd
import naked_ce_monthly_backtest as m

cfg = m.BacktestConfig()
spot = m.load_spot(cfg.spot_csv)
calendar = m.build_trading_calendar(spot)
calendar = [d for d in calendar if d <= date(2026, 11, 6)]

entry_date = m.next_trading_day(date(2026, 10, 27), calendar)
expiry = date(2026, 11, 24)
print(f"NOV2026 cycle: entry={entry_date}, expiry={expiry} (beyond data)")

active = False
cur = None
trades = []
tid = 0
for d in calendar:
    if d < entry_date:
        continue
    s = m.get_spot_decision_close(spot, d)
    if s is None:
        print(f"{d}: no spot"); continue
    spot_close = float(s["Close"])
    ch = m.load_option_day(d, cfg.option_data_root)
    if ch is None or ch.empty:
        print(f"{d}: no option data"); continue

    if not active:
        if d == calendar[-1]:
            continue
        new = m._select_and_sell_new_ce(spot_close, expiry, ch, cfg)
        strike, prem, sel_prem, atm, target, note = new
        if strike is None:
            print(f"{d}: no re-entry: {note}")
            continue
        tid += 1
        cur = dict(tid=tid, entry_dt=datetime.combine(d, m.EXECUTION_TIME),
                   strike=strike, prem=prem, sel=sel_prem, atm=atm,
                   entry_spot=spot_close)
        active = True
        print(f"{d}: RE-ENTRY SELL {strike} CE @ {prem:.2f} (sel {sel_prem:.2f}) "
              f"spot={spot_close:.2f} ATM={atm} | {note}")
        continue

    if spot_close >= cur["strike"]:
        bb = m.get_option_exec_open(ch, expiry, cur["strike"], "CE")
        if bb is None:
            print(f"{d}: ATM trigger but no buyback price"); continue
        units = cfg.qty_lots * cfg.lot_size
        gross = (cur["prem"] - bb) * units
        chg = m.compute_charges(cur["prem"], bb, cfg.qty_lots, cfg.lot_size,
                                cfg.brokerage_per_side, cfg.charges_pct_per_side)
        trades.append(gross - chg)
        print(f"{d}: ATM TRIGGER spot={spot_close:.2f} >= {cur['strike']} "
              f"BUYBACK @ {bb:.2f} | trade P&L = {gross - chg:.2f}")
        active = False
        continue
    print(f"{d}: hold, spot={spot_close:.2f} < {cur['strike']}")

print("\n--- End of data (spot 06-Nov, options 16-Nov) ---")
if active:
    # mark to market at the last available close of the sold strike
    ch = m.load_option_day(date(2026, 11, 16), cfg.option_data_root)
    last = None
    if ch is not None:
        tk = f"NIFTY{expiry.strftime('%d%b%y').upper()}{cur['strike']}CE.NFO"
        sub = ch[ch["Ticker"] == tk]
        if not sub.empty:
            last = float(sub.iloc[-1]["Close"])
    units = cfg.qty_lots * cfg.lot_size
    print(f"OPEN POSITION: sold {cur['strike']} CE @ {cur['prem']:.2f} on "
          f"{cur['entry_dt']:%Y-%m-%d}, entry spot {cur['entry_spot']:.2f}")
    if last is not None:
        gross = (cur["prem"] - last) * units
        chg = m.compute_charges(cur["prem"], last, cfg.qty_lots, cfg.lot_size,
                                cfg.brokerage_per_side, cfg.charges_pct_per_side)
        trades.append(gross - chg)
        print(f"Marked to market @ 16-Nov close {last:.2f} -> open trade P&L = {gross - chg:.2f}")
    else:
        print(f"No option prints for {cur['strike']} CE up to 16-Nov; "
              f"premium collected so far = {cur['prem'] * units:.2f} (max possible)")

print(f"\nNOV2026 cycle P&L to date: Rs.{sum(trades):,.2f} across {len(trades)} closed trade(s)"
      + (" + 1 open" if active else ""))
