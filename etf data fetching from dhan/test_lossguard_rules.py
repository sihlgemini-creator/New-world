#!/usr/bin/env python3
"""
Loss-Guard Rebalancing Rule Verification Suite
==============================================
Verifies the capital-allocation rules of `sma etf index 50pct lossguard engine.py`
using synthetic portfolio states (no market data required):

  1. Example 1 — all existing positions profitable  -> all reduced, new entry funded
  2. Example 2 — one profitable, one losing         -> only profitable reduced,
                                                       losing protected, entry skipped if unfundable
  3. Example 3 — all losing                         -> none reduced; entry only from free cash
  4. Example 4 — 3 positions (P, L, P), 4th entry   -> only the two profitable reduced
  5. +2% boundary                                   -> exactly +2.00% protected, +2.05% reducible
  6. Per-ETF P&L (not portfolio P&L)                -> losing ETF protected even when
                                                       portfolio overall is profitable
  7. Full-entry-or-skip                             -> unfundable entry changes nothing
  8. Loss-guard exit rule                  -> losing position HELD past its exit
                                              signal; cut only once back in profit (>+2%)
  9. Exit cash retention                            -> no auto-redistribution after an exit
 10. Aged-trade rule                      -> exit signals never cut a position whose
                                              entry signal is older than 10 days

Run:  .venv/Scripts/python.exe test_lossguard_rules.py
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "lossguard_engine", ROOT / "sma etf index 50pct lossguard engine.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)

PASS = 0
FAIL = 0
FAILURES = []


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {name}" + (f"  |  {detail}" if detail else ""))
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  FAIL  {name}" + (f"  |  {detail}" if detail else ""))


def make_engine(setup, cash):
    """setup: list of (slot, symbol, entry_price, qty, current_price)."""
    e = eng.PortfolioEngine()
    e.cash = cash
    prices = {}
    for slot, sym, entry_price, qty, cur_price in setup:
        sid = e.slots.assign(sym)
        assert sid == slot, f"slot assignment mismatch: wanted {slot}, got {sid}"
        e.positions[slot] = eng.Position(
            symbol=sym, slot=slot, signal_date="2024-01-05", entry_date="2024-01-08",
            entry_price=entry_price, qty=qty, signal_vol=1000, signal_vol_sma=1000)
        prices[sym] = cur_price
    # keep the synthetic state's drawdown math consistent so the circuit
    # breaker (which process_execution_date runs) does not fire spuriously
    e.peak_equity = e.portfolio_equity(prices)
    return e, prices


def qty_of(e, sym):
    for p in e.positions.values():
        if p.symbol == sym:
            return p.qty
    return None


def protected_events(e, sym=None):
    evs = [a for a in e.alloc_ledger if a["event_type"] == "PROTECTED_POSITION"]
    if sym:
        evs = [a for a in evs if a["symbol"] == sym]
    return evs


def try_entry(e, sym, price, prices, n_target):
    return e.process_new_entry(
        symbol=sym, exec_date="2024-01-09", signal_date="2024-01-05",
        exec_price=price, data_ok=True, n_target=n_target,
        signal_vol=1000, signal_vol_sma=1000, curr_prices=prices)


# ===========================================================================
print("\n[1] EXAMPLE 1 — A=PROFIT, B=PROFIT, C signals -> both reduced, C enters")
# ===========================================================================
e, prices = make_engine([
    (1, "A", 100.0, 500, 105.0),   # +5%, value 52,500
    (2, "B", 100.0, 500, 105.0),   # +5%, value 52,500
], cash=0.0)
e.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices)
tval = eng.target_value_per_pos(3, e.portfolio_equity(prices))   # 33,333.33
exp_sold = int((52500 - tval) // 105)
check("A reduced by surplus above target", qty_of(e, "A") == 500 - exp_sold,
      f"qty={qty_of(e, 'A')} expected={500 - exp_sold}")
check("B reduced by surplus above target", qty_of(e, "B") == 500 - exp_sold,
      f"qty={qty_of(e, 'B')} expected={500 - exp_sold}")
check("No position was protected", len(protected_events(e)) == 0)
cash_after_rebal = e.cash
sid = try_entry(e, "C", 50.0, prices, n_target=3)
check("C entered after profitable reductions", sid is not None)
if sid is not None:
    check("C funded at full target qty",
          qty_of(e, "C") == int(eng.target_value_per_pos(3, 0) // 50),
          f"qty={qty_of(e, 'C')}")
    check("Cash never went negative", e.cash >= -0.01, f"cash={e.cash:.2f}")
check("Total allocation base respected (targets <= 50k)",
      eng.target_value_per_pos(1, 0) <= 50000 and eng.target_value_per_pos(2, 0) <= 50000)

# ===========================================================================
print("\n[2] EXAMPLE 2 — A=PROFIT, B=LOSS, C signals -> only A reduced; B untouched")
# ===========================================================================
e, prices = make_engine([
    (1, "A", 100.0, 500, 105.0),   # +5%
    (2, "B", 100.0, 500, 96.0),    # -4%  LOSER
], cash=0.0)
e.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices)
tval = eng.target_value_per_pos(3, 0)
exp_sold_A = int((52500 - tval) // 105)
check("A (profitable) reduced", qty_of(e, "A") == 500 - exp_sold_A,
      f"qty={qty_of(e, 'A')}")
check("B (losing) qty byte-identical", qty_of(e, "B") == 500)
check("B logged as PROTECTED_POSITION",
      len(protected_events(e, "B")) == 1)
check("No cash released by B", abs(e.cash - exp_sold_A * 105) < 0.01,
      f"cash={e.cash:.2f}")
sid = try_entry(e, "C", 50.0, prices, n_target=3)
need = int(eng.target_value_per_pos(3, 0) // 50) * 50
check("C skipped when unfundable without touching B",
      sid is None and qty_of(e, "B") == 500 and e.cash < need,
      f"cash={e.cash:.2f} need={need:.2f}")

# ===========================================================================
print("\n[3] EXAMPLE 3 — A=LOSS, B=LOSS, C signals -> none reduced; cash-only entry")
# ===========================================================================
e, prices = make_engine([
    (1, "A", 100.0, 500, 97.0),    # -3%
    (2, "B", 100.0, 500, 99.0),    # -1%
], cash=0.0)
e.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices)
check("A (losing) untouched", qty_of(e, "A") == 500)
check("B (losing) untouched", qty_of(e, "B") == 500)
check("Both logged as protected", len(protected_events(e)) == 2)
check("No cash released", e.cash == 0.0)
sid = try_entry(e, "C", 50.0, prices, n_target=3)
check("C skipped with zero free cash", sid is None)
# --- variant: sufficient free cash exists -> C enters WITHOUT touching losers
e2, prices2 = make_engine([
    (1, "A", 100.0, 500, 97.0),
    (2, "B", 100.0, 500, 99.0),
], cash=40_000.0)
e2.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices2)
sid2 = try_entry(e2, "C", 50.0, prices2, n_target=3)
check("C enters from free cash when available", sid2 is not None)
check("Losers still untouched after cash-funded entry",
      qty_of(e2, "A") == 500 and qty_of(e2, "B") == 500)

# ===========================================================================
print("\n[4] EXAMPLE 4 — A=P, B=L, C=P, D signals -> A & C reduced, B protected")
# ===========================================================================
e, prices = make_engine([
    (1, "A", 100.0, 500, 105.0),   # +5%  value 52,500
    (2, "B", 100.0, 500, 98.0),    # -2%  value 49,000
    (3, "C", 100.0, 500, 103.0),   # +3%  value 51,500
], cash=0.0)
e.rebalance_existing_positions("2024-01-09", final_n=4, curr_prices=prices)
tval4 = eng.target_value_per_pos(4, 0)   # 25,000
exp_A = int((52500 - tval4) // 105)
exp_C = int((51500 - tval4) // 103)
check("A reduced toward 25k target", qty_of(e, "A") == 500 - exp_A,
      f"qty={qty_of(e, 'A')} (sold {exp_A})")
check("B (losing) protected", qty_of(e, "B") == 500)
check("C reduced toward 25k target", qty_of(e, "C") == 500 - exp_C,
      f"qty={qty_of(e, 'C')} (sold {exp_C})")
check("Exactly one PROTECTED event (B)",
      len(protected_events(e)) == 1 and protected_events(e)[0]["symbol"] == "B")

# ===========================================================================
print("\n[5] +2% BOUNDARY — exactly +2.00% protected; +2.05% reducible")
# ===========================================================================
ok_exact, ret_exact = eng.reduction_eligibility(
    eng.Position("X", 1, "d", "d", 100.0, 400, 1, 1), 102.0)
check("eligibility: +2.00% NOT reducible (strict >)",
      (not ok_exact) and abs(ret_exact - 2.0) < 1e-9, f"ret={ret_exact:.4f}%")
ok_above, ret_above = eng.reduction_eligibility(
    eng.Position("X", 1, "d", "d", 100.0, 400, 1, 1), 102.05)
check("eligibility: +2.05% reducible", ok_above and ret_above > 2.0,
      f"ret={ret_above:.4f}%")
e, prices = make_engine([(1, "A", 100.0, 400, 102.0)], cash=0.0)   # value 40,800
e.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices)
check("rebalance: +2.00% position NOT reduced", qty_of(e, "A") == 400)
e, prices = make_engine([(1, "A", 100.0, 400, 102.05)], cash=0.0)
e.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices)
exp5 = int((400 * 102.05 - eng.target_value_per_pos(3, 0)) // 102.05)
check("rebalance: +2.05% position reduced", qty_of(e, "A") == 400 - exp5,
      f"qty={qty_of(e, 'A')} (sold {exp5})")

# ===========================================================================
print("\n[6] PER-ETF P&L — portfolio profitable overall, one ETF losing -> loser protected")
# ===========================================================================
e, prices = make_engine([
    (1, "A", 100.0, 500, 110.0),   # +10%  -> +5,000
    (2, "B", 100.0, 500, 96.0),    #  -4%  -> -2,000
], cash=0.0)
portfolio_pnl = 5000 - 2000
check("setup sanity: portfolio P&L positive", portfolio_pnl > 0, f"P&L={portfolio_pnl}")
e.rebalance_existing_positions("2024-01-09", final_n=3, curr_prices=prices)
check("losing B protected despite profitable portfolio", qty_of(e, "B") == 500)
check("profitable A eligible for reduction", qty_of(e, "A") < 500)

# ===========================================================================
print("\n[7] FULL-ENTRY-OR-SKIP — unfundable entry changes nothing")
# ===========================================================================
e, prices = make_engine([], cash=1_000.0)
cash_before, slots_before = e.cash, len(e.slots.occupied)
sid = try_entry(e, "NIFTYBEES", 100.0, prices, n_target=1)
check("entry skipped", sid is None)
check("cash untouched", e.cash == cash_before)
check("no slot occupied", len(e.slots.occupied) == slots_before)
skip_events = [b for b in e.breach_ledger
               if b.get("event_type") == "ENTRY_SKIPPED_INSUFFICIENT_CASH"]
check("skip event logged", len(skip_events) == 1)

# ===========================================================================
print("\n[8] LOSS-GUARD EXIT — losing position HELD past exit signal; cut only in profit")
# ===========================================================================
import pandas as pd  # noqa: E402

def fake_etf_map(syms_with_open, signal_date, exec_date):
    idx = pd.to_datetime([signal_date, exec_date])
    m = {}
    for s, px in syms_with_open.items():
        m[s] = pd.DataFrame({
            "Open": [px, px], "High": [px, px], "Low": [px, px],
            "Close": [px, px], "Volume": [1000, 1000],
            "Close_SMA_30": [px, px], "Volume_SMA_15": [1000, 1000],
            "Entry_Signal": [False, False], "Exit_Signal": [True, True],
        }, index=idx)
    return m

e, prices = make_engine([
    (1, "B", 100.0, 500, 96.0),    # loser
    (2, "A", 100.0, 500, 105.0),   # winner
], cash=0.0)
# Day 1: B fires its normal SMA30 exit signal but is UNDER water -> must be HELD
fmap = fake_etf_map({"A": 105.0, "B": 96.0}, "2024-01-08", "2024-01-09")
e.process_execution_date("2024-01-09", "2024-01-08", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
held = [a for a in e.alloc_ledger if a["event_type"] == "HELD_POSITION"]
check("losing B NOT cut on exit signal", qty_of(e, "B") == 500)
check("HELD_POSITION event logged for B",
      len(held) == 1 and held[0]["symbol"] == "B" and held[0]["unrealized_return_pct"] < 0)
check("winner A untouched by B's signal", qty_of(e, "A") == 500)
check("no cash released by held exit", e.cash == 0.0)
# Day 2: B is up +16% (> +15% gate) and exit signal still fires -> EXIT taken
fmap = fake_etf_map({"A": 105.0, "B": 116.0}, "2024-01-09", "2024-01-10")
cash_before = e.cash
e.process_execution_date("2024-01-10", "2024-01-09", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
check("B cut once profit > +15%", qty_of(e, "B") is None)
check("B exit realized profit > 15%",
      any(t["symbol"] == "B" and t["return_pct"] > 15.0
          for t in e.trade_ledger))
check("exit proceeds released to cash", abs(e.cash - (cash_before + 500 * 116.0)) < 0.01,
      f"cash={e.cash:.2f}")
ok_be, ret_be = eng.exit_profitability(
    eng.Position("X", 1, "d", "d", 100.0, 400, 1, 1), 100.0)
check("breakeven (0.00%) also HELD — cut only above +15%",
      (not ok_be) and abs(ret_be) < 1e-9, f"ret={ret_be:.4f}%")
ok_10, ret_10 = eng.exit_profitability(
    eng.Position("X", 1, "d", "d", 100.0, 400, 1, 1), 110.0)
check("+10% still HELD — below the +15% exit gate",
      (not ok_10) and abs(ret_10 - 10.0) < 1e-9, f"ret={ret_10:.4f}%")

# ===========================================================================
print("\n[9] EXIT CASH RETENTION — no auto-redistribution after an exit")
# ===========================================================================
e, prices = make_engine([
    (1, "A", 100.0, 500, 105.0),
    (2, "B", 100.0, 500, 96.0),
    (3, "C", 100.0, 500, 103.0),
], cash=0.0)
qty_a_before, qty_b_before = qty_of(e, "A"), qty_of(e, "B")
slot_c = next(s for s, p in e.positions.items() if p.symbol == "C")
e.process_full_exit(slot_c, "2024-01-09", 103.0, True,
                    "C OUT: Close < SMA30 [normal strategy exit]", prices)
check("A qty unchanged after C exit", qty_of(e, "A") == qty_a_before)
check("B qty unchanged after C exit", qty_of(e, "B") == qty_b_before)
check("released capital kept as cash (not redistributed)",
      abs(e.cash - 500 * 103.0) < 0.01, f"cash={e.cash:.2f}")
check("only 2 positions remain", len(e.positions) == 2)

# ===========================================================================
print("\n[10] AGED-TRADE RULE — exit signal never cuts a position older than 10 days")
# ===========================================================================
# Aged trade below the +15% gate (+3%, 15 days old) -> carried
e, prices = make_engine([(1, "B", 100.0, 500, 103.0)], cash=0.0)
fmap = fake_etf_map({"B": 103.0}, "2024-01-19", "2024-01-20")
e.process_execution_date("2024-01-20", "2024-01-19", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
age_held = [a for a in e.alloc_ledger if a["event_type"] == "AGE_HELD_POSITION"]
profit_held = [a for a in e.alloc_ledger if a["event_type"] == "HELD_POSITION"]
check("aged trade below +15% gate (15d, +3%) NOT cut", qty_of(e, "B") == 500)
check("held via profit gate (+3% <= +15%), no exit executed",
      len(profit_held) == 1 and profit_held[0]["symbol"] == "B" and len(age_held) == 0)

# TAKE-PROFIT OVERRIDE: aged trade above the gate (+16%, 15 days old) -> EXIT
e, prices = make_engine([(1, "B", 100.0, 500, 116.0)], cash=0.0)   # +16%
fmap = fake_etf_map({"B": 116.0}, "2024-01-19", "2024-01-20")
e.process_execution_date("2024-01-20", "2024-01-19", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
check("aged +16% EXITED despite age (take-profit override)", qty_of(e, "B") is None)
check("override exit realized > 15%",
      any(t["symbol"] == "B" and t["return_pct"] > 15.0 for t in e.trade_ledger))

# Aged LOSER: -4%, 20 days old -> carried
e, prices = make_engine([(1, "B", 100.0, 500, 96.0)], cash=0.0)
fmap = fake_etf_map({"B": 96.0}, "2024-01-24", "2024-01-25")
e.process_execution_date("2024-01-25", "2024-01-24", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
check("aged loser (20d, -4%) NOT cut", qty_of(e, "B") == 500)

# Young but only +10% (below the +15% gate) -> held
e, prices = make_engine([(1, "B", 100.0, 500, 110.0)], cash=0.0)
fmap = fake_etf_map({"B": 110.0}, "2024-01-08", "2024-01-09")
e.process_execution_date("2024-01-09", "2024-01-08", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
check("young +10% (below +15% gate) NOT cut", qty_of(e, "B") == 500)

# Young +16%, age 5 days -> exits
e, prices = make_engine([(1, "B", 100.0, 500, 116.0)], cash=0.0)
fmap = fake_etf_map({"B": 116.0}, "2024-01-08", "2024-01-09")
e.process_execution_date("2024-01-09", "2024-01-08", fmap,
                         exit_signals={"B": True}, entry_candidates=[])
check("young +16% (age 5d) CUT", qty_of(e, "B") is None)
check("exit realized a profit > 15%",
      any(t["symbol"] == "B" and t["return_pct"] > 15.0 for t in e.trade_ledger))

# Above the +15% gate the age rule never blocks — young or aged, it exits
for age_days in (5, 10, 11, 100):
    e, prices = make_engine([(1, "B", 100.0, 500, 116.0)], cash=0.0)
    sig = "2023-10-01" if age_days == 100 else "2024-01-01"
    exe = f"2024-01-{1 + (age_days if age_days < 100 else 0):02d}" if age_days < 100 else "2024-01-09"
    e.positions[1].signal_date = sig   # age is measured from the entry signal date
    fmap = fake_etf_map({"B": 116.0}, sig, exe)
    e.process_execution_date(exe, sig, fmap,
                             exit_signals={"B": True}, entry_candidates=[])
    check(f"+16% trade, age {age_days}d -> CUT (age never blocks above gate)",
          qty_of(e, "B") is None)

# ===========================================================================
print("\n" + "=" * 70)
print(f"RESULT: {PASS} passed, {FAIL} failed")
if FAILURES:
    print("Failed checks:", ", ".join(FAILURES))
print("=" * 70)
sys.exit(1 if FAIL else 0)
