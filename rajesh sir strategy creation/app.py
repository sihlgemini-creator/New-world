"""Stage 2 Streamlit dashboard — trading-terminal style — for the SARAL
MONEYMAKER price-ladder system.

Layout mirrors the user's trading-terminal template: top bar, settings strip,
editable stock-rules table, four panels row (quote / edit rules / ladder /
position & P&L), bottom row (order entry / orders / trade log), footer bar.

SAFETY: PAPER TRADING ONLY. The market-data feed is a placeholder (SARAL API
UNVERIFIED — no live prices are ever fabricated), the Order Entry buttons are
hard-disabled, and control buttons only flip session-state flags and append to
data/audit.log. No real order path exists anywhere in this module.

Importing this module has no side effects; call `main()` or run
`streamlit run app.py`.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.config_store import ConfigStore, validate_config
from core.ladder import PriceLadder
from core.ledger import FillLedger
from core.models import GlobalSettings, StockConfig
from simulator.paper_market import PaperMarket

DATA_DIR = "data"
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")
AUDIT_LOG_PATH = os.path.join(DATA_DIR, "audit.log")

SESSION_DEFAULTS = {
    "last_price": {},     # symbol -> last known (paper/sim) price or None
    "ledgers": {},        # symbol -> FillLedger.to_dict() (paper sessions)
    "ladders": {},        # symbol -> PriceLadder.to_dict() snapshot
    "orders": [],         # paper-sim order records (display only)
    "trading_active": False,
    "trading_paused": False,
    "emergency_stop": False,
    "demo_loaded": False,
}

# Demo seed values (clearly DEMO data — NOT live prices).
DEMO_STOCKS = [
    ("RELIANCE", 2486.00, 3.00, 1.50, 1000, 5000, 20000),
    ("HDFCBANK", 1738.00, 2.00, 1.00, 1000, 5000, 10000),
    ("TCS", 3418.00, 5.00, 2.00, 500, 2500, 5000),
    ("INFY", 1650.00, 4.00, 1.50, 1000, 5000, 10000),
    ("ICICIBANK", 1285.00, 2.50, 1.00, 1000, 5000, 8000),
]

STOCK_COLUMNS = [
    "enabled", "symbol", "ltp", "bid", "ask",
    "reference_price", "sell_gap", "buyback_gap",
    "sell_qty", "buy_qty", "max_shares_to_sell",
    "current_sell_price", "current_buy_price",
    "inventory", "avg_buy", "avg_sell",
    "unrealized_pnl", "realized_pnl", "status",
]

STATUS_PILL = {
    "WAITING_TO_SELL": ('<span class="pill pill-grey">Waiting</span>'),
    "SELL_TRIGGERED": ('<span class="pill pill-amber">Active</span>'),
    "SELL_ORDER_PENDING": ('<span class="pill pill-amber">Active</span>'),
    "SELL_PARTIALLY_FILLED": ('<span class="pill pill-amber">Active</span>'),
    "WAITING_TO_BUY_BACK": ('<span class="pill pill-amber">Active</span>'),
    "BUYBACK_TRIGGERED": ('<span class="pill pill-amber">Active</span>'),
    "BUYBACK_ORDER_PENDING": ('<span class="pill pill-amber">Active</span>'),
    "BUYBACK_PARTIALLY_FILLED": ('<span class="pill pill-amber">Active</span>'),
    "CYCLE_COMPLETE": ('<span class="pill pill-green">Done</span>'),
    "CANCELLED": ('<span class="pill pill-grey">Cancelled</span>'),
    "ERROR_REQUIRES_RECONCILIATION": ('<span class="pill pill-red">Error</span>'),
}


# ---------------------------------------------------------------- helpers

def ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def get_store() -> ConfigStore:
    ensure_data_dir()
    return ConfigStore(CONFIG_PATH)


def load_configs() -> Tuple[GlobalSettings, List[StockConfig]]:
    return get_store().load()


def write_audit(event: str, details: Optional[dict] = None) -> None:
    """Append one timestamped JSON line to data/audit.log."""
    ensure_data_dir()
    record = {"ts": datetime.now().isoformat(timespec="seconds"),
              "event": event, "details": details or {}}
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def page_config() -> None:
    """Streamlit page config (must be the first st call)."""
    import streamlit as st
    st.set_page_config(page_title="Saral MoneyMaker — Trading Template",
                       page_icon="📈", layout="wide",
                       initial_sidebar_state="collapsed")


def render_css() -> None:
    """Shared dark-navy trading-terminal CSS (badges, pills, cards)."""
    import streamlit as st
    st.markdown(
        """
        <style>
        .stApp { background-color: #0a1628; }
        .mono { font-family: 'Consolas','Courier New', monospace; }
        .muted { color: #7a9cc4; }
        .pos { color: #00c853 !important; }
        .neg { color: #ff5252 !important; }
        .amber { color: #ffb300 !important; }
        .blue  { color: #2979ff !important; }
        .badge {
            display: inline-block; padding: 3px 10px; border-radius: 5px;
            font-weight: 700; font-family: monospace; font-size: 12px;
        }
        .badge-amber { background: #33270a; color: #ffb300; border: 1px solid #ffb300; }
        .badge-green { background: #0a2e1a; color: #00c853; border: 1px solid #00c853; }
        .badge-red   { background: #331010; color: #ff5252; border: 1px solid #ff5252; }
        .badge-grey  { background: #12233d; color: #7a9cc4; border: 1px solid #1e3a5f; }
        .badge-blue  { background: #0a1c3d; color: #2979ff; border: 1px solid #2979ff; }
        .pill {
            display: inline-block; padding: 2px 10px; border-radius: 10px;
            font-size: 11px; font-weight: 700; font-family: monospace;
        }
        .pill-green { background: #0a2e1a; color: #00c853; border: 1px solid #00c853; }
        .pill-red   { background: #331010; color: #ff5252; border: 1px solid #ff5252; }
        .pill-amber { background: #33270a; color: #ffb300; border: 1px solid #ffb300; }
        .pill-grey  { background: #12233d; color: #7a9cc4; border: 1px solid #1e3a5f; }
        .panel {
            background: #0f1f38; border: 1px solid #1e3a5f; border-radius: 8px;
            padding: 12px 14px; height: 100%;
        }
        .panel-title {
            color: #e8f0fe; font-size: 13px; font-weight: 700;
            letter-spacing: .08em; text-transform: uppercase; margin-bottom: 8px;
        }
        .metric-card {
            background: #0f1f38; border: 1px solid #1e3a5f; border-radius: 8px;
            padding: 8px 12px; margin-bottom: 6px;
        }
        .metric-card .label { color: #7a9cc4; font-size: 11px; }
        .metric-card .value { font-family: monospace; font-size: 17px; font-weight: 700; color: #e8f0fe; }
        .section-title {
            color: #e8f0fe; font-size: 14px; font-weight: 700;
            letter-spacing: .08em; text-transform: uppercase; margin: 4px 0 8px 0;
        }
        .footer-strip {
            background: #0f1f38; border: 1px solid #1e3a5f; border-radius: 8px;
            padding: 10px 16px; margin-top: 14px;
            display: flex; gap: 28px; flex-wrap: wrap;
            font-family: monospace; font-size: 13px; color: #e8f0fe;
        }
        .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%;
               margin-right: 6px; }
        .dot-green { background: #00c853; } .dot-amber { background: #ffb300; }
        h1, h2, h3, h4 { color: #e8f0fe; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# Backwards-compatible alias (tests / earlier stages reference inject_css).
inject_css = render_css


def fmt_inr(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:,.2f}"


def stocks_to_frame(stocks: List[StockConfig],
                    ladders: Dict[str, dict],
                    ledgers: Dict[str, dict],
                    last_prices: Optional[Dict[str, Optional[float]]] = None
                    ) -> pd.DataFrame:
    """Build the editable stock-rules table; per-row values keyed by symbol."""
    last_prices = last_prices or {}
    rows = []
    for s in stocks:
        led = ledgers.get(s.symbol)
        lad = ladders.get(s.symbol)
        ltp = last_prices.get(s.symbol)
        if led:
            inv = led["starting_inventory"] + sum(
                f["qty"] if f["side"] == "BUY" else -f["qty"]
                for f in led["fills"])
            sold = sum(f["qty"] for f in led["fills"] if f["side"] == "SELL")
            bought = sum(f["qty"] for f in led["fills"] if f["side"] == "BUY")
            avg_sell = (sum(f["qty"] * f["price"] for f in led["fills"]
                            if f["side"] == "SELL") / sold) if sold else None
            realized = round(_ledger_realized(led), 2)
        else:
            inv, sold, bought, avg_sell, realized = s.starting_inventory, 0, 0, None, 0.0
        avg_buy = _ledger_avg_buy(led) if led else None
        unrealized = round((ltp - avg_buy) * inv, 2) if (ltp and avg_buy) else 0.0
        if lad and lad.get("levels"):
            first_open = next((lv for lv in lad["levels"]
                               if lv["sell_filled_qty"] == 0), None)
            cur_sell = (first_open["trigger_price"] if first_open
                        else lad["levels"][-1]["trigger_price"])
            active_bb = [lv for lv in lad["levels"]
                         if lv["buyback_trigger_price"] is not None
                         and lv["state"] not in ("CYCLE_COMPLETE", "CANCELLED")]
            cur_buy = active_bb[0]["buyback_trigger_price"] if active_bb else None
        else:
            cur_sell = (s.reference_price + s.sell_gap
                        if s.reference_price and s.sell_gap else None)
            cur_buy = None
        rows.append({
            "enabled": s.enabled,
            "symbol": s.symbol,
            "ltp": ltp if ltp is not None else "—",
            "bid": "—",
            "ask": "—",
            "reference_price": s.reference_price,
            "sell_gap": s.sell_gap,
            "buyback_gap": s.buyback_drop,
            "sell_qty": s.sell_qty,
            "buy_qty": s.buyback_qty,
            "max_shares_to_sell": s.max_shares_to_sell,
            "current_sell_price": cur_sell if cur_sell is not None else "—",
            "current_buy_price": cur_buy if cur_buy is not None else "—",
            "inventory": inv,
            "avg_buy": round(avg_buy, 2) if avg_buy else "—",
            "avg_sell": round(avg_sell, 2) if avg_sell else "—",
            "unrealized_pnl": unrealized,
            "realized_pnl": realized,
            "status": "Active" if s.enabled else "Inactive",
        })
    return pd.DataFrame(rows, columns=STOCK_COLUMNS)


def _ledger_realized(led: dict) -> float:
    """Realized P&L replaying the ledger's FIFO-average logic on a dict."""
    qty = led["starting_inventory"]
    value = 0.0
    realized = 0.0
    for f in led["fills"]:
        if f["side"] == "BUY":
            qty += f["qty"]
            value += f["qty"] * f["price"]
        else:
            avg = value / qty if qty > 0 else 0.0
            realized += f["qty"] * (f["price"] - avg)
            qty -= f["qty"]
            value -= f["qty"] * avg
    return realized


def _ledger_avg_buy(led: Optional[dict]) -> Optional[float]:
    if not led:
        return None
    qty = led["starting_inventory"] + sum(
        f["qty"] for f in led["fills"] if f["side"] == "BUY")
    if qty <= 0:
        return None
    value = sum(f["qty"] * f["price"] for f in led["fills"] if f["side"] == "BUY")
    return value / qty if qty else None


def frame_to_stocks(df: pd.DataFrame) -> List[StockConfig]:
    """Convert the edited table back to StockConfigs (per-row, keyed by symbol)."""
    stocks = []
    for _, r in df.iterrows():
        sym = str(r.get("symbol", "")).strip()
        if not sym or sym.lower() == "nan":
            continue

        def num(v, default=0.0):
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        stocks.append(StockConfig(
            enabled=bool(r.get("enabled", False)),
            symbol=sym,
            exchange="NSE",
            instrument_id=str(r.get("instrument_id", "") or ""),
            reference_price=num(r.get("reference_price")),
            sell_gap=num(r.get("sell_gap")),
            buyback_drop=num(r.get("buyback_gap")),
            sell_qty=int(num(r.get("sell_qty"))),
            buyback_qty=int(num(r.get("buy_qty"))),
            max_shares_to_sell=int(num(r.get("max_shares_to_sell"))),
            starting_inventory=int(num(r.get("inventory"))),
        ))
    return stocks


def ladder_to_frame(ladder: PriceLadder, fills: Optional[List[dict]] = None
                    ) -> pd.DataFrame:
    """Ladder display frame; per-level realized gross P&L from fill data."""
    per_level: Dict[int, dict] = {}
    for f in fills or []:
        if f.get("level_id") is None:
            continue
        agg = per_level.setdefault(f["level_id"], {"sell": 0.0, "buy": 0.0})
        agg[f["side"].lower()] += f["qty"] * f["price"]
    rows = []
    for lv in ladder.levels:
        agg = per_level.get(lv.index)
        gross = (agg["sell"] - agg["buy"]) if agg else 0.0
        bb_avg = (agg["buy"] / lv.buyback_filled_qty
                  if agg and lv.buyback_filled_qty > 0 else None)
        # Buyback price: actual fill-based trigger when known, else preview.
        bb_price = lv.buyback_trigger_price
        if bb_price is None:
            bb_price = (lv.sell_avg_fill_price or lv.trigger_price) - lv.buyback_drop
        rows.append({
            "level": lv.index,
            "reference_price": ladder.config.reference_price,
            "sell_trigger": lv.trigger_price,
            "req_sell_qty": lv.sell_qty,
            "fill_sell_qty": lv.sell_filled_qty,
            "avg_sell_fill": lv.sell_avg_fill_price,
            "buyback_price": bb_price,
            "req_buyback_qty": lv.buyback_qty,
            "fill_buyback_qty": lv.buyback_filled_qty,
            "avg_buyback_fill": bb_avg,
            "status": lv.state.value,
            "realized_gross_pnl": round(gross, 2),
        })
    return pd.DataFrame(rows)


def ladder_preview_frame(config: StockConfig) -> pd.DataFrame:
    """Fresh preview of a stock's ladder from its current parameters."""
    return ladder_to_frame(PriceLadder(config))


def seed_demo_stocks(stocks: List[StockConfig]) -> List[StockConfig]:
    """Return stocks + the five demo symbols (DEMO data, not live prices)."""
    existing = {s.symbol for s in stocks}
    for sym, ref, gap, bb, qty, maxq, inv in DEMO_STOCKS:
        if sym in existing:
            continue
        stocks.append(StockConfig(
            enabled=True, symbol=sym, exchange="NSE",
            reference_price=ref, sell_gap=gap, buyback_drop=bb,
            sell_qty=qty, buyback_qty=qty, max_shares_to_sell=maxq,
            starting_inventory=inv))
    return stocks


# ---------------------------------------------------------------- main

def main() -> None:
    import streamlit as st

    page_config()
    render_css()
    for k, v in SESSION_DEFAULTS.items():
        st.session_state.setdefault(k, dict(v) if isinstance(v, dict) else v)

    gs, stocks = load_configs()

    # ============ 1. TOP BAR ============
    top = st.columns([4, 1, 1, 1, 1])
    top[0].markdown("### 📈 Saral MoneyMaker — Trading Template")
    clock = datetime.now().strftime("%H:%M:%S")
    top[1].markdown(f'<div class="metric-card" style="text-align:center">'
                    f'<div class="value mono">{clock}</div></div>',
                    unsafe_allow_html=True)
    top[2].button("⚙ Settings")
    start_disabled = st.session_state.trading_active or st.session_state.emergency_stop
    if top[3].button("▶ Start Trading", disabled=start_disabled):
        st.session_state.trading_active = True
        st.session_state.trading_paused = False
        write_audit("TRADING_START", {"mode": "PAPER"})
        st.rerun()
    if top[4].button("■ Stop", disabled=not st.session_state.trading_active):
        st.session_state.trading_active = False
        st.session_state.trading_paused = False
        write_audit("TRADING_STOP")
        st.rerun()
    st.markdown(
        '<span class="dot dot-amber"></span>'
        '<span class="badge badge-amber">Disconnected (Demo)</span> '
        '<span class="badge badge-green">TRADING MODE: PAPER</span> '
        '<span class="badge badge-grey">PAPER/NO FEED</span>'
        + (' <span class="badge badge-red">🛑 EMERGENCY STOP</span>'
           if st.session_state.emergency_stop else ""),
        unsafe_allow_html=True)

    # ============ 2. SETTINGS STRIP ============
    st.markdown('<div class="section-title">Settings</div>',
                unsafe_allow_html=True)
    s = st.columns([1, 1, 1, 1, 1, 1, 1, 1, 1])
    market = s[0].selectbox("Market", ["NSE", "BSE", "NFO"], index=0)
    product = s[1].selectbox("Product", ["INTRADAY", "DELIVERY"], index=0)
    order_type = s[2].selectbox("Order Type", ["LIMIT", "MARKET"], index=0)
    s[3].selectbox("Price Diff Mode", ["Absolute ₹", "Percentage %"], index=0)
    default_qty = s[4].number_input("Default Qty", value=int(gs.default_qty or 1000),
                                    step=100)
    tick_size = s[5].number_input("Tick Size", value=float(gs.tick_size or 0.05),
                                  step=0.05, format="%.2f")
    s[6].selectbox("Valid Till", ["DAY", "IOC"], index=0)
    if s[7].button("✔ Apply to All"):
        new_gs = GlobalSettings.from_dict(
            {**gs.to_dict(), "exchange": market, "product_type": product,
             "order_type": order_type, "default_qty": int(default_qty),
             "tick_size": float(tick_size)})
        get_store().save(new_gs, stocks)
        write_audit("APPLY_TO_ALL", new_gs.to_dict())
        st.success("Settings applied to all stocks.")
        st.rerun()
    if s[8].button("💾 Save Template"):
        new_gs = GlobalSettings.from_dict(
            {**gs.to_dict(), "exchange": market, "product_type": product,
             "order_type": order_type, "default_qty": int(default_qty),
             "tick_size": float(tick_size)})
        errs = validate_config(new_gs, stocks)
        if errs:
            for e in errs:
                st.error(e)
        else:
            get_store().save(new_gs, stocks)
            write_audit("SAVE_TEMPLATE", new_gs.to_dict())
            st.success("Template saved to data/config.json.")

    st.divider()

    # ============ 3. STOCK RULES ============
    head = st.columns([2, 2, 2, 2])
    head[0].markdown('<div class="section-title">Stock Rules (Editable for Today)'
                     '</div>', unsafe_allow_html=True)
    if head[1].button("➕ Add Stock"):
        st.session_state["_add_stock"] = True
        st.rerun()
    if head[2].button("📥 Load from Excel"):
        st.session_state["_show_upload"] = True
        st.rerun()
    save_today = head[3].button("💾 Save Today's Settings")

    if st.session_state.pop("_add_stock", False):
        nsym = st.text_input("New stock symbol")
        if st.button("Add") and nsym.strip():
            sym_u = nsym.strip().upper()
            if any(x.symbol == sym_u for x in stocks):
                st.warning("Symbol already exists.")
            else:
                stocks.append(StockConfig(symbol=sym_u, enabled=True,
                                          exchange=market))
                get_store().save(gs, stocks)
                write_audit("STOCK_ADD", {"symbol": sym_u})
                st.rerun()

    if st.session_state.pop("_show_upload", False):
        up = st.file_uploader("Upload CSV / Excel of stock rules",
                              type=["csv", "xlsx"])
        if up is not None:
            try:
                udf = (pd.read_csv(up) if up.name.endswith(".csv")
                       else pd.read_excel(up))
                imported = frame_to_stocks(udf.rename(columns=str.lower))
                if imported:
                    by_sym = {x.symbol: x for x in stocks}
                    by_sym.update({x.symbol: x for x in imported})
                    stocks = list(by_sym.values())
                    get_store().save(gs, stocks)
                    write_audit("STOCK_IMPORT_FILE",
                                {"count": len(imported), "name": up.name})
                    st.success(f"Imported {len(imported)} stock(s).")
                    st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Import failed: {exc}")

    if not stocks:
        st.info("No stocks configured.")
        if st.button("🧪 Load demo stocks (DEMO DATA — not live prices)"):
            stocks = seed_demo_stocks(stocks)
            get_store().save(gs, stocks)
            st.session_state.demo_loaded = True
            write_audit("DEMO_STOCKS_LOADED", {"count": len(stocks)})
            st.rerun()
        return

    df = stocks_to_frame(stocks, st.session_state.ladders,
                         st.session_state.ledgers, st.session_state.last_price)
    edited = st.data_editor(
        df,
        column_config={
            "enabled": st.column_config.CheckboxColumn("✔"),
            "symbol": st.column_config.TextColumn("Symbol", disabled=True),
            "ltp": st.column_config.TextColumn("LTP (₹)", disabled=True),
            "bid": st.column_config.TextColumn("Bid (₹)", disabled=True),
            "ask": st.column_config.TextColumn("Ask (₹)", disabled=True),
            "current_sell_price": st.column_config.TextColumn("Current Sell (₹)",
                                                              disabled=True),
            "current_buy_price": st.column_config.TextColumn("Current Buy (₹)",
                                                             disabled=True),
            "inventory": st.column_config.NumberColumn("Inventory", disabled=True),
            "avg_buy": st.column_config.TextColumn("Avg Buy (₹)", disabled=True),
            "avg_sell": st.column_config.TextColumn("Avg Sell (₹)", disabled=True),
            "unrealized_pnl": st.column_config.NumberColumn("Unrealized P&L (₹)",
                                                            disabled=True),
            "realized_pnl": st.column_config.NumberColumn("Realized P&L (₹)",
                                                          disabled=True),
            "status": st.column_config.TextColumn("Status", disabled=True),
        },
        width="stretch", key="stock_editor")
    new_stocks = frame_to_stocks(edited)

    # Action row: per-stock Edit/Delete approximation (Streamlit data_editor
    # has no per-row action buttons — see README caveats).
    act = st.columns([2, 1, 1, 3])
    del_sym = act[0].selectbox("Delete stock", [x.symbol for x in new_stocks],
                               key="del_sel")
    if act[1].button("🗑 Delete", type="primary"):
        new_stocks = [x for x in new_stocks if x.symbol != del_sym]
        for bucket in ("ladders", "ledgers", "last_price"):
            st.session_state[bucket].pop(del_sym, None)
        get_store().save(gs, new_stocks)
        write_audit("STOCK_DELETE", {"symbol": del_sym})
        st.rerun()

    if save_today:
        errs = validate_config(gs, new_stocks)
        if errs:
            for e in errs:
                st.error(e)
        else:
            changed = {x.symbol for x in new_stocks} | {x.symbol for x in stocks}
            for sym in changed:
                st.session_state.ladders.pop(sym, None)
            get_store().save(gs, new_stocks)
            write_audit("STOCKS_SAVE", {"count": len(new_stocks)})
            st.success(f"Saved {len(new_stocks)} stock(s) — other stocks' "
                       f"ladders untouched.")
            st.rerun()

    # ============ 4. FOUR PANELS ROW ============
    sym = st.selectbox("Selected stock", [x.symbol for x in new_stocks],
                       key="sel_stock")
    cfg = next(x for x in new_stocks if x.symbol == sym)
    snap = st.session_state.ledgers.get(sym)
    lad_snap = st.session_state.ladders.get(sym)
    led = FillLedger.from_dict(snap) if snap else None
    lad = PriceLadder.from_dict(cfg, lad_snap) if lad_snap else PriceLadder(cfg)
    ltp = st.session_state.last_price.get(sym)

    p1, p2, p3, p4 = st.columns(4)

    # ---- Panel 1: Selected Stock quote ----
    with p1:
        st.markdown(f'<div class="panel"><div class="panel-title">Selected Stock: '
                    f'{sym}</div>', unsafe_allow_html=True)
        if ltp is not None and cfg.reference_price:
            chg = ltp - cfg.reference_price
            chg_pct = chg / cfg.reference_price * 100
            ltp_html = (f'<span class="mono pos" style="font-size:26px">'
                        f'₹ {ltp:,.2f}</span> '
                        f'<span class="mono {"pos" if chg >= 0 else "neg"}">'
                        f'{chg:+.2f} ({chg_pct:+.2f}%)</span>')
        else:
            ltp_html = ('<span class="mono muted" style="font-size:22px">—</span> '
                        '<span class="badge badge-grey">PAPER/NO FEED</span>')
        st.markdown(ltp_html, unsafe_allow_html=True)
        q = st.columns(2)
        for i, (lbl, val) in enumerate([("High", "—"), ("Low", "—"),
                                        ("Open", "—"), ("Prev Close", "—")]):
            q[i % 2].markdown(
                f'<div class="metric-card"><div class="label">{lbl}</div>'
                f'<div class="value mono muted">{val}</div></div>',
                unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Panel 2: Edit Trading Rules ----
    with p2:
        st.markdown(f'<div class="panel"><div class="panel-title">Edit Trading '
                    f'Rules ({sym})</div>', unsafe_allow_html=True)
        r = st.columns(3)
        er_ref = r[0].number_input("Reference Price", value=float(cfg.reference_price),
                                   step=float(tick_size or 0.05), format="%.2f")
        er_gap = r[1].number_input("Sell Gap", value=float(cfg.sell_gap),
                                   step=float(tick_size or 0.05), format="%.2f")
        er_bb = r[2].number_input("Buyback Gap", value=float(cfg.buyback_drop),
                                  step=float(tick_size or 0.05), format="%.2f")
        r2 = st.columns(3)
        er_sq = r2[0].number_input("Sell Qty", value=int(cfg.sell_qty), step=100)
        er_bq = r2[1].number_input("Buy Qty", value=int(cfg.buyback_qty), step=100)
        er_max = r2[2].number_input("Max Sell Qty", value=int(cfg.max_shares_to_sell),
                                    step=500)
        r3 = st.columns(3)
        er_inv = r3[0].number_input("Starting Inventory",
                                    value=int(cfg.starting_inventory), step=100)
        er_loss = r3[1].number_input("Daily Loss Limit (₹)", value=0.0,
                                     step=1000.0)
        er_sqoff = r3[2].text_input("Square Off Time", value=gs.stop_new_orders_time)
        rb = st.columns(2)
        if rb[0].button("✔ Update Rules"):
            updated = StockConfig(
                enabled=cfg.enabled, symbol=cfg.symbol, exchange=cfg.exchange,
                instrument_id=cfg.instrument_id,
                reference_price=float(er_ref), sell_gap=float(er_gap),
                buyback_drop=float(er_bb), sell_qty=int(er_sq),
                buyback_qty=int(er_bq), max_shares_to_sell=int(er_max),
                starting_inventory=int(er_inv))
            others = [x for x in new_stocks if x.symbol != cfg.symbol]
            errs = validate_config(gs, others + [updated])
            if errs:
                for e in errs:
                    st.error(e)
            else:
                get_store().save(gs, others + [updated])
                st.session_state.ladders.pop(sym, None)  # regenerate this stock only
                write_audit("RULES_UPDATE", {"symbol": sym,
                                             "daily_loss_limit": float(er_loss),
                                             "square_off_time": er_sqoff})
                st.success(f"Rules updated for {sym} only.")
                st.rerun()
        if rb[1].button("↺ Reset"):
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Panel 3: Price Ladder ----
    with p3:
        st.markdown(f'<div class="panel"><div class="panel-title">Price Ladder '
                    f'({sym})</div>', unsafe_allow_html=True)
        lad_df = ladder_to_frame(lad, snap["fills"] if snap else None)
        if lad_df.empty:
            st.markdown('<span class="muted">No levels (check sell qty / max '
                        'sell qty).</span>', unsafe_allow_html=True)
        else:
            show = lad_df[["level", "sell_trigger", "buyback_price",
                           "req_sell_qty", "status"]].copy()
            show.columns = ["Level", "Sell Price (₹)", "Buyback Price (₹)",
                            "Qty", "Status"]
            show["Status"] = show["Status"].map(
                lambda s: STATUS_PILL.get(s, s))
            st.markdown(
                show.to_html(escape=False, index=False,
                             classes="mono", border=0),
                unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Panel 4: Position & P&L ----
    with p4:
        st.markdown(f'<div class="panel"><div class="panel-title">Position & '
                    f'P&L ({sym})</div>', unsafe_allow_html=True)
        inv = led.inventory if led else cfg.starting_inventory
        sold = led.total_sell_qty if led else 0
        bought = led.total_buy_qty if led else 0
        avg_buy = led.avg_buy_price if led else None
        avg_sell = led.avg_sell_price if led and sold else None
        realized = led.realized_pnl if led else 0.0
        unrealized = ((ltp - avg_buy) * inv) if (led and ltp and avg_buy) else None
        total = realized + (unrealized or 0.0)

        def pnl_row(label, val, bold=False):
            if val is None:
                v, cls = "—", "muted"
            else:
                v, cls = f"₹ {val:,.2f}", ("pos" if val >= 0 else "neg")
            w = "font-weight:700;" if bold else ""
            st.markdown(f'<div class="metric-card"><div class="label">{label}</div>'
                        f'<div class="value mono {cls}" style="{w}">{v}</div></div>',
                        unsafe_allow_html=True)

        m = st.columns(2)
        with m[0]:
            st.markdown(f'<div class="metric-card"><div class="label">Current '
                        f'Inventory</div><div class="value mono">{inv}</div></div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="metric-card"><div class="label">Total Sold '
                        f'Qty</div><div class="value mono">{sold}</div></div>',
                        unsafe_allow_html=True)
            pnl_row("Avg Buy Price",
                    avg_buy if (led and avg_buy) else None)
        with m[1]:
            st.markdown(f'<div class="metric-card"><div class="label">Total Bought '
                        f'Qty</div><div class="value mono">{bought}</div></div>',
                        unsafe_allow_html=True)
            pnl_row("Avg Sell Price", avg_sell)
            pnl_row("Unrealized P&L (₹)", unrealized)
            pnl_row("Realized P&L (₹)", realized)
        pnl_row("Total P&L (₹)", total, bold=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()

    # ============ 5. BOTTOM ROW ============
    b1, b2, b3 = st.columns(3)

    # ---- Order Entry (DISABLED — no order path exists) ----
    with b1:
        st.markdown(f'<div class="panel"><div class="panel-title">Order Entry '
                    f'({sym})</div>', unsafe_allow_html=True)
        side = st.radio("Side", ["BUY", "SELL"], horizontal=True, label_visibility="collapsed")
        oq = st.number_input("Quantity", value=int(cfg.sell_qty or 1), step=100)
        pt = st.selectbox("Price Type", ["LIMIT", "MARKET"])
        op = st.number_input("Price", value=float(ltp or cfg.reference_price or 0.0),
                             step=float(tick_size or 0.05), format="%.2f")
        lbl = "Place Buy Order" if side == "BUY" else "Place Sell Order"
        st.button(lbl, disabled=True,
                  type="primary" if side == "BUY" else "secondary")
        st.caption("🔒 LIVE ORDERING DISABLED — SARAL API NOT VERIFIED")
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Orders (Today) ----
    with b2:
        st.markdown('<div class="panel"><div class="panel-title">Orders '
                    '(Today)</div>', unsafe_allow_html=True)
        if st.session_state.orders:
            odf = pd.DataFrame(st.session_state.orders)
            st.dataframe(odf, width="stretch", hide_index=True)
        else:
            st.markdown('<span class="muted">No orders yet… (paper engine '
                        'idle)</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Trade Log (Today) ----
    with b3:
        st.markdown('<div class="panel"><div class="panel-title">Trade Log '
                    '(Today)</div>', unsafe_allow_html=True)
        if led and led.fills:
            tdf = pd.DataFrame([{
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Symbol": sym,
                "Side": f.side.value,
                "Qty": f.qty,
                "Price": f.price,
                "P&L (₹)": round(f.qty * (f.price - avg_buy), 2)
                if (f.side.value == "SELL" and avg_buy) else 0.0,
            } for f in led.fills])
            st.dataframe(tdf, width="stretch", hide_index=True)
        else:
            st.markdown('<span class="muted">No trades yet…</span>',
                        unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- Paper simulation (kept from previous stage) ----
    with st.expander("🧪 Run Paper Simulation (SIMULATED — no real orders, "
                     "no live data)"):
        series_txt = st.text_input("Price series (comma-separated)",
                                   value="2486, 2489, 2492, 2488, 2484, 2482")
        if st.button("▶ Run simulation"):
            try:
                prices = [float(x) for x in series_txt.split(",") if x.strip()]
                if not prices:
                    raise ValueError("empty series")
                sim_ladder = PriceLadder(cfg)
                sim_ledger = FillLedger(starting_inventory=cfg.starting_inventory)
                market_sim = PaperMarket(sim_ladder, sim_ledger)
                for i, p in enumerate(prices, start=1):
                    for act in market_sim.on_price(p):
                        st.session_state.orders.append({
                            "Time": f"T+{i}",
                            "Symbol": sym,
                            "Side": act.order.side.value,
                            "Qty": act.order.qty,
                            "Price": act.order.price,
                            "Status": "PAPER-OPEN",
                            "Filled Qty": 0,
                            "Action": "—",
                        })
                st.session_state.last_price[sym] = prices[-1]
                st.session_state.ledgers[sym] = sim_ledger.to_dict()
                st.session_state.ladders[sym] = sim_ladder.to_dict()
                write_audit("PAPER_SIMULATION", {"symbol": sym, "prices": prices})
                st.success(f"SIMULATED {len(prices)} ticks. Realized P&L: "
                           f"₹ {sim_ledger.realized_pnl:,.2f}")
                st.rerun()
            except ValueError as exc:
                st.error(f"Invalid price series: {exc}")

    # ============ 6. FOOTER BAR ============
    active_n = sum(1 for x in new_stocks if x.enabled)
    total_realized = 0.0
    total_unrealized = 0.0
    inv_value = 0.0
    for x in new_stocks:
        lsnap = st.session_state.ledgers.get(x.symbol)
        ltp_x = st.session_state.last_price.get(x.symbol)
        if lsnap:
            total_realized += _ledger_realized(lsnap)
        inv_x = (lsnap["starting_inventory"] if lsnap else x.starting_inventory)
        avg_b = _ledger_avg_buy(lsnap) or x.reference_price
        if ltp_x:
            total_unrealized += (ltp_x - avg_b) * inv_x
        inv_value += inv_x * (ltp_x or x.reference_price or 0.0)
    st.markdown(
        '<div class="footer-strip">'
        '<span><span class="dot dot-amber"></span>SARAL API: Not Connected</span>'
        '<span><span class="dot dot-amber"></span>Market: —</span>'
        f'<span>Total Stocks: {len(new_stocks)}</span>'
        f'<span>Active: {active_n}</span>'
        f'<span>Total Inventory Value: ₹ {inv_value:,.2f}</span>'
        f'<span class="{"pos" if total_realized >= 0 else "neg"}">Today\'s '
        f'Realized P&L: ₹ {total_realized:,.2f}</span>'
        f'<span class="{"pos" if total_unrealized >= 0 else "neg"}">Today\'s '
        f'Unrealized P&L: ₹ {total_unrealized:,.2f}</span>'
        '</div>',
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
