#!/usr/bin/env python3
"""AlgoTest Simulator automation entry point.

Usage:
    python main.py login      open a browser so you can log in once manually
    python main.py inspect    dump the post-login UI (verify selectors)
    python main.py test       process the first 3 signals only
    python main.py run        process every signal (resumes automatically)
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime

import config
from engine import Simulator
from greeks_select import build_spread
from signals_io import (load_done_ids, append_result, read_signals, write_summary)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("AlgoTest")


def base_row(sig) -> dict:
    et = sig["entry_time"]
    return {
        "Signal_ID": sig["Signal_ID"],
        "Signal_Date": et.date().isoformat() if pd_notna(et) else None,
        "Signal_Time": et.strftime("%H:%M:%S") if pd_notna(et) else None,
        "Signal_Direction": sig["signal_direction"],
        "Confirmation_Time": sig.get("confirmation_time"),
        "Execution_Time": sig.get("execution_time"),
        "Execution_Type": sig.get("execution_type"),
        "Signal_Open": sig.get("signal_open"),
        "Signal_High": sig.get("signal_high"),
        "Signal_Low": sig.get("signal_low"),
        "Signal_Close": sig.get("signal_close"),
    }


def pd_notna(v) -> bool:
    return v is not None and str(v) not in ("NaT", "None", "nan")


def process_signal(sim: Simulator, sig) -> dict:
    """Full per-signal workflow. Returns one output row."""
    row = base_row(sig)
    row.update(Underlying=config.UNDERLYING, Lot_Size=None, Number_Of_Lots=1,
               SELL_Target_Delta=config.SELL_TARGET_DELTA,
               BUY_Target_Delta=config.BUY_TARGET_DELTA,
               SELL_Action="SELL", BUY_Action="BUY")
    try:
        et: datetime = sig["entry_time"].to_pydatetime()
        sim.navigate_to_datetime(et)
        expiry_label = sim.select_expiry(config.EXPIRY_RULE)
        row["Expiry_Date"] = expiry_label
        row["Historical_Spot"] = sim.read_spot()
        row["Selected_Option_Chain_Time"] = sim.current_datetime_label()

        chain = sim.read_chain()
        if not chain:
            row["Processing_Status"] = "DATA_UNAVAILABLE"
            row["Error_Message"] = "no option-chain rows for this date/time"
            return row

        otype, sell_leg, buy_leg = build_spread(
            chain, sig["signal_direction"],
            config.SELL_TARGET_DELTA, config.BUY_TARGET_DELTA)
        row["Option_Type"] = otype
        if sell_leg is None or buy_leg is None:
            row["Processing_Status"] = "DATA_UNAVAILABLE"
            row["Error_Message"] = "no valid deltas in chain snapshot"
            return row

        # validation rules (spec section 9)
        expected_type = "PE" if sig["signal_direction"] == "BUY" else "CE"
        assert otype == expected_type, f"option type mismatch: {otype} != {expected_type}"
        assert abs(abs(sell_leg.delta) - config.SELL_TARGET_DELTA) == sell_leg.deviation

        row.update(
            SELL_Strike=sell_leg.strike, SELL_Delta=sell_leg.delta,
            SELL_Delta_Deviation=sell_leg.deviation, SELL_Premium=sell_leg.premium,
            BUY_Strike=buy_leg.strike, BUY_Delta=buy_leg.delta,
            BUY_Delta_Deviation=buy_leg.deviation, BUY_Premium=buy_leg.premium,
            Strike_Difference=abs(sell_leg.strike - buy_leg.strike),
        )
        if sell_leg.premium is not None and buy_leg.premium is not None:
            row["Spread_Credit"] = round(sell_leg.premium - buy_leg.premium, 2)
        row["Processing_Status"] = "OK"
    except Exception as e:  # noqa: BLE001 - per-signal isolation is the spec
        row["Processing_Status"] = "ERROR"
        row["Error_Message"] = str(e)[:300]
    return row


def run(limit: int | None):
    signals = read_signals(config.INPUT_EXCEL, config.INPUT_SHEET)
    if limit:
        signals = signals.head(limit)
    done = load_done_ids(config.OUTPUT_EXCEL)
    todo = signals[~signals["Signal_ID"].isin(done)]
    log.info("signals: %d total, %d already done, %d to process",
             len(signals), len(done), len(todo))
    if todo.empty:
        log.info("nothing to do.")
        return

    from playwright.sync_api import sync_playwright
    log_rows = []
    with sync_playwright() as pw:
        sim = Simulator(pw)
        sim.open()
        if not sim.is_logged_in():
            sim.wait_for_manual_login()
            sim.open()
        for i, sig in enumerate(todo.itertuples(), 1):
            row = None
            for attempt in range(config.MAX_RETRIES_PER_SIGNAL + 1):
                row = process_signal(sim, sig)
                if row["Processing_Status"] != "ERROR":
                    break
                log.warning("  attempt %d failed for %s: %s",
                            attempt + 1, sig.Signal_ID, row["Error_Message"])
                time.sleep(2)
                try:
                    sim.open()
                except Exception:
                    pass
            if config.SAVE_EVERY_SIGNAL:
                append_result(config.OUTPUT_EXCEL, row)
            log_rows.append({"Signal_ID": sig.Signal_ID, "time": str(sig.entry_time),
                             "status": row["Processing_Status"],
                             "error": row.get("Error_Message")})
            log.info("[%d/%d] %s %s %s -> %s %s",
                     i, len(todo), sig.Signal_ID, sig.signal_direction,
                     sig.entry_time, row["Processing_Status"],
                     f"SELL {row.get('SELL_Strike')} / BUY {row.get('BUY_Strike')}"
                     if row["Processing_Status"] == "OK" else row.get("Error_Message", ""))
            time.sleep(config.PER_SIGNAL_DELAY_S)
        sim.close()
    log.info("\n%s", write_summary(config.OUTPUT_EXCEL, config.PROCESSING_LOG,
                                   config.SUMMARY_TXT, len(signals), log_rows))


def login_only():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        sim = Simulator(pw)
        sim.open()
        if sim.is_logged_in():
            log.info("Already logged in.")
        else:
            sim.wait_for_manual_login()
        sim.close()


def inspect():
    """Dump the post-login UI so selectors can be verified/adjusted."""
    import json
    from pathlib import Path
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        sim = Simulator(pw)
        sim.open()
        if not sim.is_logged_in():
            sim.wait_for_manual_login()
            sim.open()
        btn = sim._visible('[data-testid="calendar-view-show-button"]')
        if btn:
            btn.click()
            sim.page.wait_for_timeout(1500)
        out = Path("inspect/postlogin_dump.html")
        out.parent.mkdir(exist_ok=True)
        out.write_text(sim.page.content(), encoding="utf-8")
        sim.page.screenshot(path="inspect/postlogin.png", full_page=False)
        els = sim.page.evaluate("""() => {
            const out = [];
            document.querySelectorAll('button, input, select, [role=dialog] *').forEach(e => {
                const r = e.getBoundingClientRect(); if (!r.width) return;
                const t = (e.innerText || e.value || e.placeholder || '').trim().slice(0, 60);
                if (t) out.push({tag: e.tagName, text: t, type: e.type || '',
                                 testid: e.getAttribute('data-testid') || ''});
            });
            return out;
        }""")
        Path("inspect/postlogin_elements.json").write_text(json.dumps(els, indent=1), encoding="utf-8")
        log.info("dumped inspect/postlogin_dump.html, postlogin.png, postlogin_elements.json")
        sim.close()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "login":
        login_only()
    elif cmd == "inspect":
        inspect()
    elif cmd == "test":
        run(config.LIMIT_SIGNALS or 3)
    elif cmd == "run":
        run(config.LIMIT_SIGNALS)
    else:
        print(__doc__)
