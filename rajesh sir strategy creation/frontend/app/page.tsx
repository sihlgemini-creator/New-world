"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// Symbols kept as escapes so this file stays plain ASCII.
const RU = "\u20B9";        // rupee sign
const ICO_PLAY = "\u25B6";
const ICO_STOP = "\u25A0";
const ICO_GEAR = "\u2699";
const ICO_UP = "\u2B06";
const ICO_CHART = "\u{1F4C8}";  // chart
const ICO_TRASH = "\u{1F5D1}";  // trash
const ICO_LOCK = "\u{1F512}";   // lock

// ---------------------------------------------------------------- types

interface GlobalSettings {
  exchange: string;
  product_type: string;
  order_type: string;
  validity: string;
  default_qty: number;
  tick_size: number;
  trading_start: string;
  stop_new_orders_time: string;
  max_order_value: number;
  daily_loss_limit: number;
  max_open_orders: number;
  max_position_size: number;
}

interface StockCfg {
  enabled: boolean;
  symbol: string;
  exchange: string;
  instrument_id: string;
  reference_price: number;
  sell_gap: number;
  buyback_drop: number;
  sell_qty: number;
  buyback_qty: number;
  max_shares_to_sell: number;
  starting_inventory: number;
}

interface LedgerSummary {
  inventory: number;
  total_buy_qty: number;
  total_sell_qty: number;
  avg_buy_price: number;
  avg_sell_price: number;
  realized_pnl: number;
  unrealized_pnl: number | null;
  total_pnl: number;
}

interface LadderSummary {
  levels: number;
  waiting: number;
  active: number;
  complete: number;
  next_sell_trigger: number | null;
}

interface StockSnap {
  config: StockCfg;
  ltp: number | null;
  bid: number | null;
  ask: number | null;
  ltp_simulated?: boolean;
  ladder: LadderSummary;
  ledger: LedgerSummary;
  status: string;
}

interface SimOrder {
  time: string; symbol: string; side: string; qty: number;
  price: number; status: string; filled_qty: number;
}

interface SimTrade {
  time: string; symbol: string; side: string; qty: number;
  price: number; level_id: number | null; pnl: number;
}

interface AppState {
  global_settings: GlobalSettings;
  stocks: StockSnap[];
  connection: string;
  market_data: string;
  engine_status: string;
  feed_status: string;
  trading: { running: boolean; paused: boolean; emergency_stopped: boolean };
  live_trading_enabled: boolean;
  simulated_orders: SimOrder[];
  simulated_trades: SimTrade[];
}

interface LadderLevel {
  index: number;
  trigger_price: number;
  sell_qty: number;
  buyback_qty: number;
  buyback_drop: number;
  state: string;
  sell_filled_qty: number;
  sell_avg_fill_price: number | null;
  buyback_trigger_price: number | null;
  buyback_filled_qty: number;
}

const DEMO_STOCKS: StockCfg[] = [
  { enabled: true, symbol: "RELIANCE", exchange: "NSE", instrument_id: "", reference_price: 2486, sell_gap: 3.0, buyback_drop: 1.5, sell_qty: 1000, buyback_qty: 1000, max_shares_to_sell: 5000, starting_inventory: 20000 },
  { enabled: true, symbol: "HDFCBANK", exchange: "NSE", instrument_id: "", reference_price: 1738, sell_gap: 2.0, buyback_drop: 1.0, sell_qty: 1000, buyback_qty: 1000, max_shares_to_sell: 5000, starting_inventory: 10000 },
  { enabled: true, symbol: "TCS", exchange: "NSE", instrument_id: "", reference_price: 3418, sell_gap: 5.0, buyback_drop: 2.0, sell_qty: 500, buyback_qty: 500, max_shares_to_sell: 2500, starting_inventory: 5000 },
  { enabled: true, symbol: "INFY", exchange: "NSE", instrument_id: "", reference_price: 1650, sell_gap: 4.0, buyback_drop: 1.5, sell_qty: 1000, buyback_qty: 1000, max_shares_to_sell: 5000, starting_inventory: 10000 },
  { enabled: true, symbol: "ICICIBANK", exchange: "NSE", instrument_id: "", reference_price: 1285, sell_gap: 2.5, buyback_drop: 1.0, sell_qty: 1000, buyback_qty: 1000, max_shares_to_sell: 5000, starting_inventory: 8000 },
];

function fmt(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "-";
  return n.toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = Array.isArray(body.detail)
        ? body.detail.map((e: { msg?: string } | string) => (typeof e === "string" ? e : e.msg || JSON.stringify(e))).join("; ")
        : body.detail || detail;
    } catch { /* ignore */ }
    throw new Error(String(detail));
  }
  return res.json() as Promise<T>;
}

function Clock() {
  const [now, setNow] = useState<string>("");
  useEffect(() => {
    const tick = () => setNow(new Date().toLocaleTimeString("en-IN", { hour12: false }));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);
  return <span className="mono" style={{ fontSize: 16 }}>{now || "--:--:--"}</span>;
}

function levelPill(state: string) {
  if (state === "WAITING_TO_SELL") return <span className="pill pill-grey">Waiting</span>;
  if (state === "CYCLE_COMPLETE") return <span className="pill pill-green">Done</span>;
  if (state === "CANCELLED") return <span className="pill pill-red">Cancelled</span>;
  return <span className="pill pill-amber">Active</span>;
}

function levelAction(state: string): string {
  switch (state) {
    case "WAITING_TO_SELL": return "Sell on trigger";
    case "SELL_ORDER_PENDING": case "SELL_TRIGGERED": return "Sell pending";
    case "WAITING_TO_BUY_BACK": return "Buyback on trigger";
    case "BUYBACK_ORDER_PENDING": case "BUYBACK_TRIGGERED": return "Buyback pending";
    case "CYCLE_COMPLETE": return "-";
    default: return "-";
  }
}

// ---------------------------------------------------------------- page

export default function Home() {
  const [state, setState] = useState<AppState | null>(null);
  const [offline, setOffline] = useState(false);
  const [selected, setSelected] = useState<string>("");
  const [cfgDraft, setCfgDraft] = useState<GlobalSettings | null>(null);
  const [rowDrafts, setRowDrafts] = useState<Record<string, StockCfg>>({});
  const [newSymbol, setNewSymbol] = useState("");
  const [ladder, setLadder] = useState<LadderLevel[]>([]);
  const [msg, setMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [simPrices, setSimPrices] = useState("");
  const [orderQty, setOrderQty] = useState("1000");
  const [orderPrice, setOrderPrice] = useState("");
  const [orderSide, setOrderSide] = useState<"BUY" | "SELL">("BUY");
  const [priceType, setPriceType] = useState<"LIMIT" | "MARKET">("LIMIT");
  const fileRef = useRef<HTMLInputElement>(null);

  const poll = useCallback(async () => {
    try {
      const s = await apiFetch<AppState>("/api/state");
      setState(s);
      setOffline(false);
      setCfgDraft((prev) => prev ?? s.global_settings);
      setRowDrafts((prev) => {
        const next = { ...prev };
        for (const snap of s.stocks) {
          if (!next[snap.config.symbol]) next[snap.config.symbol] = snap.config;
        }
        for (const key of Object.keys(next)) {
          if (!s.stocks.some((x) => x.config.symbol === key)) delete next[key];
        }
        return next;
      });
      setSelected((prev) => (prev && s.stocks.some((x) => x.config.symbol === prev))
        ? prev
        : s.stocks[0]?.config.symbol ?? "");
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    poll();
    const id = setInterval(poll, 2000);
    return () => clearInterval(id);
  }, [poll]);

  useEffect(() => {
    if (!selected) { setLadder([]); return; }
    let cancelled = false;
    const load = async () => {
      try {
        const d = await apiFetch<{ levels: LadderLevel[] }>(`/api/stocks/${encodeURIComponent(selected)}/ladder`);
        if (!cancelled) setLadder(d.levels);
      } catch { if (!cancelled) setLadder([]); }
    };
    load();
    const id = setInterval(load, 2000);
    return () => { cancelled = true; clearInterval(id); };
  }, [selected]);

  const selSnap = useMemo(
    () => state?.stocks.find((s) => s.config.symbol === selected) ?? null,
    [state, selected]
  );
  const selDraft = selSnap ? rowDrafts[selSnap.config.symbol] ?? selSnap.config : null;
  const selUnrealized = selSnap && selSnap.ltp != null && selSnap.ltp_simulated
    ? (selSnap.ltp - selSnap.ledger.avg_buy_price) * selSnap.ledger.inventory
    : selSnap?.ledger.unrealized_pnl ?? null;

  const flash = (kind: "ok" | "err", text: string) => setMsg({ kind, text });

  // -------------------------------------------------- actions

  const startTrading = async () => {
    try { await apiFetch("/api/trading/start", { method: "POST", body: "{}" }); flash("ok", "Trading started (paper)."); poll(); }
    catch (e) { flash("err", String(e)); }
  };
  const stopTrading = async () => {
    try { await apiFetch("/api/trading/emergency-stop", { method: "POST", body: "{}" }); flash("ok", "Emergency stop issued."); poll(); }
    catch (e) { flash("err", String(e)); }
  };

  const saveConfig = async () => {
    if (!cfgDraft) return;
    try {
      await apiFetch("/api/config", { method: "POST", body: JSON.stringify({ global_settings: cfgDraft }) });
      flash("ok", "Template saved.");
    } catch (e) { flash("err", String(e)); }
  };

  const applyToAll = async () => {
    if (!state || !cfgDraft) return;
    try {
      for (const snap of state.stocks) {
        const c = snap.config;
        await apiFetch(`/api/stocks/${encodeURIComponent(c.symbol)}`, {
          method: "PUT",
          body: JSON.stringify({ ...c, exchange: cfgDraft.exchange }),
        });
      }
      flash("ok", "Settings applied to all stocks.");
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const saveRow = async (symbol: string) => {
    const draft = rowDrafts[symbol];
    if (!draft) return;
    try {
      await apiFetch(`/api/stocks/${encodeURIComponent(symbol)}`, { method: "PUT", body: JSON.stringify(draft) });
      flash("ok", `${symbol} saved.`);
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const saveAllRows = async () => {
    if (!state) return;
    try {
      for (const snap of state.stocks) {
        const d = rowDrafts[snap.config.symbol];
        if (d && d !== snap.config) {
          await apiFetch(`/api/stocks/${encodeURIComponent(snap.config.symbol)}`, { method: "PUT", body: JSON.stringify(d) });
        }
      }
      flash("ok", "Today's settings saved.");
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const addStock = async () => {
    const sym = newSymbol.trim().toUpperCase();
    if (!sym) return;
    try {
      const c = state?.global_settings;
      await apiFetch("/api/stocks", {
        method: "POST",
        body: JSON.stringify({
          enabled: false, symbol: sym, exchange: c?.exchange ?? "NSE",
          instrument_id: "", reference_price: 0, sell_gap: 0, buyback_drop: 0,
          sell_qty: c?.default_qty ?? 1, buyback_qty: c?.default_qty ?? 1,
          max_shares_to_sell: (c?.default_qty ?? 1) * 5, starting_inventory: 0,
        }),
      });
      setNewSymbol("");
      flash("ok", `${sym} added.`);
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const deleteStock = async (symbol: string) => {
    try {
      await apiFetch(`/api/stocks/${encodeURIComponent(symbol)}`, { method: "DELETE" });
      flash("ok", `${symbol} deleted.`);
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const loadDemo = async () => {
    try {
      for (const d of DEMO_STOCKS) {
        try { await apiFetch("/api/stocks", { method: "POST", body: JSON.stringify(d) }); }
        catch { /* already exists */ }
      }
      flash("ok", "Demo stocks loaded (DEMO DATA - not live prices).");
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const loadCsv = (file: File) => {
    const reader = new FileReader();
    reader.onload = async () => {
      const text = String(reader.result || "");
      const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      let added = 0;
      for (const line of lines) {
        const cols = line.split(",").map((c) => c.trim());
        if (!cols[0] || cols[0].toLowerCase() === "symbol") continue;
        const cfg: StockCfg = {
          enabled: true,
          symbol: cols[0].toUpperCase(),
          exchange: "NSE",
          instrument_id: "",
          reference_price: Number(cols[1]) || 0,
          sell_gap: Number(cols[2]) || 0,
          buyback_drop: Number(cols[3]) || 0,
          sell_qty: Number(cols[4]) || 0,
          buyback_qty: Number(cols[5]) || 0,
          max_shares_to_sell: Number(cols[6]) || 0,
          starting_inventory: Number(cols[7]) || 0,
        };
        try { await apiFetch("/api/stocks", { method: "POST", body: JSON.stringify(cfg) }); added++; }
        catch { /* skip */ }
      }
      flash("ok", `CSV loaded - ${added} stock(s) added.`);
      poll();
    };
    reader.readAsText(file);
  };

  const runSimulate = async () => {
    if (!selected) return;
    const prices = simPrices.split(",").map((p) => Number(p.trim())).filter((p) => !Number.isNaN(p) && p > 0);
    if (!prices.length) { flash("err", "Enter comma-separated prices to simulate."); return; }
    try {
      await apiFetch("/api/simulate", { method: "POST", body: JSON.stringify({ symbol: selected, prices }) });
      flash("ok", `Simulated ${prices.length} tick(s) on ${selected} (paper only).`);
      poll();
    } catch (e) { flash("err", String(e)); }
  };

  const updateDraft = (symbol: string, patch: Partial<StockCfg>) => {
    setRowDrafts((prev) => {
      const base = prev[symbol] ?? state?.stocks.find((s) => s.config.symbol === symbol)?.config;
      if (!base) return prev;
      return { ...prev, [symbol]: { ...base, ...patch } };
    });
  };

  const num = (v: string) => (v === "" ? 0 : Number(v));

  // -------------------------------------------------- footer aggregates
  const totalStocks = state?.stocks.length ?? 0;
  const activeCount = state?.stocks.filter((s) => s.config.enabled).length ?? 0;
  const invValue = state?.stocks.reduce((acc, s) => acc + s.ledger.inventory * s.config.reference_price, 0) ?? 0;
  const realizedTotal = state?.stocks.reduce((acc, s) => acc + s.ledger.realized_pnl, 0) ?? 0;
  const simUnrealizedTotal = state?.stocks.reduce((acc, s) =>
    s.ltp != null && s.ltp_simulated
      ? acc + (s.ltp - s.ledger.avg_buy_price) * s.ledger.inventory
      : acc, 0) ?? 0;
  const anySimLtp = state?.stocks.some((s) => s.ltp_simulated) ?? false;

  // -------------------------------------------------- render
  const gs = cfgDraft;
  const noFeed = !state || state.market_data === "NO FEED";

  return (
    <div className="page">
      {offline && (
        <div className="banner-offline">
          Backend offline - start <span className="mono">uvicorn api.server:app --port 8000</span>
        </div>
      )}

      {/* 1. TOP BAR */}
      <div className="card">
        <div className="topbar">
          <h1>Saral MoneyMaker - Trading Template</h1>
          <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
            <Clock />
            <button className="btn-dark" onClick={() => document.getElementById("settings-strip")?.scrollIntoView({ behavior: "smooth" })}>
              {ICO_GEAR} Settings
            </button>
            <button className="btn-green" onClick={startTrading} disabled={offline}>{ICO_PLAY} Start Trading</button>
            <button className="btn-red" onClick={stopTrading} disabled={offline}>{ICO_STOP} Stop</button>
          </div>
        </div>
        <div className="badge-row">
          <span><span className="dot dot-amber" />Disconnected (Demo)</span>
          <span className="pill pill-green">TRADING MODE: PAPER</span>
          {state?.feed_status === "SIMULATED DEMO FEED"
            ? <span className="pill pill-amber">SIMULATED DEMO FEED</span>
            : <span className="pill pill-blue">PAPER/NO FEED</span>}
          {state?.engine_status === "RUNNING" && <span className="pill pill-green">ENGINE RUNNING</span>}
          {state?.engine_status === "PAUSED" && <span className="pill pill-amber">ENGINE PAUSED</span>}
          {state?.engine_status === "EMERGENCY_STOPPED" && <span className="pill pill-red">ENGINE EMERGENCY STOPPED</span>}
          {state?.trading.running && <span className="pill pill-green">RUNNING</span>}
          {state?.trading.paused && <span className="pill pill-amber">PAUSED</span>}
          {state?.trading.emergency_stopped && <span className="pill pill-red">EMERGENCY STOPPED</span>}
        </div>
      </div>

      {/* 2. SETTINGS STRIP */}
      <div className="card" id="settings-strip" style={{ marginTop: 12 }}>
        {gs && (
          <div className="settings-strip">
            <div className="field">
              <label>Market</label>
              <select value={gs.exchange} onChange={(e) => setCfgDraft({ ...gs, exchange: e.target.value })}>
                <option>NSE</option><option>BSE</option>
              </select>
            </div>
            <div className="field">
              <label>Product</label>
              <select value={gs.product_type} onChange={(e) => setCfgDraft({ ...gs, product_type: e.target.value })}>
                <option>INTRADAY</option><option>DELIVERY</option>
              </select>
            </div>
            <div className="field">
              <label>Order Type</label>
              <select value={gs.order_type} onChange={(e) => setCfgDraft({ ...gs, order_type: e.target.value })}>
                <option>LIMIT</option><option>MARKET</option>
              </select>
            </div>
            <div className="field">
              <label>Price Diff Mode</label>
              <select value="ABS"><option value="ABS">Absolute {RU}</option></select>
            </div>
            <div className="field">
              <label>Default Qty</label>
              <input type="number" value={gs.default_qty} onChange={(e) => setCfgDraft({ ...gs, default_qty: num(e.target.value) })} />
            </div>
            <div className="field">
              <label>Tick Size</label>
              <input type="number" step="0.01" value={gs.tick_size} onChange={(e) => setCfgDraft({ ...gs, tick_size: num(e.target.value) })} />
            </div>
            <div className="field">
              <label>Valid Till</label>
              <select value={gs.validity} onChange={(e) => setCfgDraft({ ...gs, validity: e.target.value })}>
                <option>DAY</option><option>IOC</option>
              </select>
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn-green btn-sm" onClick={applyToAll} disabled={offline}>Apply to All</button>
              <button className="btn-blue btn-sm" onClick={saveConfig} disabled={offline}>Save Template</button>
            </div>
          </div>
        )}
        {msg && <div className={msg.kind === "err" ? "error-text" : "ok-text"}>{msg.text}</div>}
      </div>

      {/* 3. STOCK RULES TABLE */}
      <div className="card" style={{ marginTop: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
          <h3 style={{ margin: 0 }}>Stock Rules (Editable for Today)</h3>
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <input className="symbol-input" style={{ width: 120 }} placeholder="SYMBOL"
              value={newSymbol} onChange={(e) => setNewSymbol(e.target.value.toUpperCase())} />
            <button className="btn-blue btn-sm" onClick={addStock} disabled={offline}>+ Add Stock</button>
            <button className="btn-dark btn-sm" onClick={() => fileRef.current?.click()} disabled={offline}>{ICO_UP} Load from Excel</button>
            <input ref={fileRef} type="file" accept=".csv" style={{ display: "none" }}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) loadCsv(f); e.target.value = ""; }} />
            <button className="btn-blue btn-sm" onClick={saveAllRows} disabled={offline}>Save Today&apos;s Settings</button>
          </div>
        </div>
        {state && state.stocks.length === 0 && (
          <div style={{ textAlign: "center", padding: "28px 0" }}>
            <p className="muted">No stocks configured.</p>
            <button className="btn-green" onClick={loadDemo} disabled={offline}>
              {ICO_CHART} Load demo stocks (DEMO DATA - not live prices)
            </button>
          </div>
        )}
        {state && state.stocks.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th><input type="checkbox" style={{ width: "auto" }}
                    checked={state.stocks.every((s) => (rowDrafts[s.config.symbol] ?? s.config).enabled)}
                    onChange={(e) => state.stocks.forEach((s) => updateDraft(s.config.symbol, { enabled: e.target.checked }))} /></th>
                  <th>Symbol</th><th>LTP ({RU})</th><th>Bid ({RU})</th><th>Ask ({RU})</th>
                  <th>Reference Price ({RU})</th><th>Sell Gap ({RU})</th><th>Buyback Gap ({RU})</th>
                  <th>Sell Qty</th><th>Buy Qty</th><th>Max Sell Qty</th>
                  <th>Current Sell Price ({RU})</th><th>Current Buy Price ({RU})</th>
                  <th>Inventory</th><th>Avg Buy ({RU})</th><th>Avg Sell ({RU})</th>
                  <th>Unrealized P&amp;L ({RU})</th><th>Realized P&amp;L ({RU})</th>
                  <th>Status</th><th>Action</th>
                </tr>
              </thead>
              <tbody>
                {state.stocks.map((snap) => {
                  const c = rowDrafts[snap.config.symbol] ?? snap.config;
                  const nextTrigger = snap.ladder.next_sell_trigger;
                  const buyPrev = nextTrigger != null ? nextTrigger - c.buyback_drop : null;
                  return (
                    <tr key={snap.config.symbol}
                      className={snap.config.symbol === selected ? "selected-row" : ""}
                      onClick={() => setSelected(snap.config.symbol)} style={{ cursor: "pointer" }}>
                      <td onClick={(e) => e.stopPropagation()}>
                        <input type="checkbox" style={{ width: "auto" }} checked={c.enabled}
                          onChange={(e) => updateDraft(snap.config.symbol, { enabled: e.target.checked })} />
                      </td>
                      <td className="mono" style={{ fontWeight: 700 }}>{snap.config.symbol}</td>
                      <td className="mono green">
                        {fmt(snap.ltp)}
                        {snap.ltp_simulated && (
                          <span className="pill pill-amber" style={{ marginLeft: 4, fontSize: 10, padding: "1px 5px" }}>SIM</span>
                        )}
                      </td>
                      <td className="mono">{fmt(snap.bid)}</td>
                      <td className="mono">{fmt(snap.ask)}</td>
                      <td onClick={(e) => e.stopPropagation()}><input type="number" step="0.05" value={c.reference_price} onChange={(e) => updateDraft(snap.config.symbol, { reference_price: num(e.target.value) })} /></td>
                      <td onClick={(e) => e.stopPropagation()}><input type="number" step="0.05" value={c.sell_gap} onChange={(e) => updateDraft(snap.config.symbol, { sell_gap: num(e.target.value) })} /></td>
                      <td onClick={(e) => e.stopPropagation()}><input type="number" step="0.05" value={c.buyback_drop} onChange={(e) => updateDraft(snap.config.symbol, { buyback_drop: num(e.target.value) })} /></td>
                      <td onClick={(e) => e.stopPropagation()}><input type="number" value={c.sell_qty} onChange={(e) => updateDraft(snap.config.symbol, { sell_qty: num(e.target.value) })} /></td>
                      <td onClick={(e) => e.stopPropagation()}><input type="number" value={c.buyback_qty} onChange={(e) => updateDraft(snap.config.symbol, { buyback_qty: num(e.target.value) })} /></td>
                      <td onClick={(e) => e.stopPropagation()}><input type="number" value={c.max_shares_to_sell} onChange={(e) => updateDraft(snap.config.symbol, { max_shares_to_sell: num(e.target.value) })} /></td>
                      <td className="mono">{fmt(nextTrigger)}</td>
                      <td className="mono">{fmt(buyPrev)}</td>
                      <td className="mono">{snap.ledger.inventory.toLocaleString("en-IN")}</td>
                      <td className="mono">{fmt(snap.ledger.avg_buy_price)}</td>
                      <td className="mono">{fmt(snap.ledger.avg_sell_price)}</td>
                      <td className="mono green">{
                        snap.ltp != null && snap.ltp_simulated
                          ? fmt((snap.ltp - snap.ledger.avg_buy_price) * snap.ledger.inventory)
                          : (snap.ledger.unrealized_pnl == null ? "-" : fmt(snap.ledger.unrealized_pnl))
                      }</td>
                      <td className="mono green">{fmt(snap.ledger.realized_pnl)}</td>
                      <td>{c.enabled ? <span className="pill pill-green">Active</span> : <span className="pill pill-grey">Inactive</span>}</td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <button className="btn-dark btn-sm" onClick={() => saveRow(snap.config.symbol)} disabled={offline}>Edit</button>{" "}
                        <button className="btn-red btn-sm" onClick={() => deleteStock(snap.config.symbol)} disabled={offline}>{ICO_TRASH}</button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* 4. FOUR CARDS */}
      {selSnap && selDraft && (
        <div className="grid4">
          {/* Selected stock */}
          <div className="card">
            <h3>Selected Stock: {selSnap.config.symbol}</h3>
            <div className="big-ltp mono green">
              {selSnap.ltp != null ? fmt(selSnap.ltp) : "-"}
              {selSnap.ltp_simulated && (
                <span className="pill pill-amber" style={{ marginLeft: 8, fontSize: 11, verticalAlign: "middle" }}>SIM</span>
              )}
            </div>
            <div className="muted" style={{ marginBottom: 10 }}>
              {selSnap.ltp_simulated
                ? "SIMULATED DEMO FEED - not a live price"
                : (noFeed ? "No feed - live prices unavailable" : "")}
            </div>
            <div className="kv"><span>Bid ({RU})</span><span className="mono">{fmt(selSnap.bid)}</span></div>
            <div className="kv"><span>Ask ({RU})</span><span className="mono">{fmt(selSnap.ask)}</span></div>
            <div className="kv"><span>High</span><span className="mono">-</span></div>
            <div className="kv"><span>Low</span><span className="mono">-</span></div>
            <div className="kv"><span>Open</span><span className="mono">-</span></div>
            <div className="kv" style={{ borderBottom: "none" }}><span>Prev Close</span><span className="mono">-</span></div>
          </div>

          {/* Edit trading rules */}
          <div className="card">
            <h3>Edit Trading Rules ({selSnap.config.symbol})</h3>
            <div className="grid3col">
              <div className="field"><label>Reference Price</label>
                <input type="number" step="0.05" value={selDraft.reference_price}
                  onChange={(e) => updateDraft(selDraft.symbol, { reference_price: num(e.target.value) })} /></div>
              <div className="field"><label>Sell Gap</label>
                <input type="number" step="0.05" value={selDraft.sell_gap}
                  onChange={(e) => updateDraft(selDraft.symbol, { sell_gap: num(e.target.value) })} /></div>
              <div className="field"><label>Buyback Gap</label>
                <input type="number" step="0.05" value={selDraft.buyback_drop}
                  onChange={(e) => updateDraft(selDraft.symbol, { buyback_drop: num(e.target.value) })} /></div>
              <div className="field"><label>Sell Qty</label>
                <input type="number" value={selDraft.sell_qty}
                  onChange={(e) => updateDraft(selDraft.symbol, { sell_qty: num(e.target.value) })} /></div>
              <div className="field"><label>Buy Qty</label>
                <input type="number" value={selDraft.buyback_qty}
                  onChange={(e) => updateDraft(selDraft.symbol, { buyback_qty: num(e.target.value) })} /></div>
              <div className="field"><label>Max Sell Qty</label>
                <input type="number" value={selDraft.max_shares_to_sell}
                  onChange={(e) => updateDraft(selDraft.symbol, { max_shares_to_sell: num(e.target.value) })} /></div>
              <div className="field"><label>Starting Inventory</label>
                <input type="number" value={selDraft.starting_inventory}
                  onChange={(e) => updateDraft(selDraft.symbol, { starting_inventory: num(e.target.value) })} /></div>
              <div className="field"><label>Daily Loss Limit ({RU})</label>
                <input type="number" value={gs?.daily_loss_limit ?? 0}
                  onChange={(e) => gs && setCfgDraft({ ...gs, daily_loss_limit: num(e.target.value) })} /></div>
              <div className="field"><label>Square Off Time</label>
                <select value={gs?.stop_new_orders_time ?? "15:00"}
                  onChange={(e) => gs && setCfgDraft({ ...gs, stop_new_orders_time: e.target.value })}>
                  <option value="15:00">15:00</option>
                  <option value="15:15">15:15</option>
                  <option value="15:30">15:30</option>
                </select></div>
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
              <button className="btn-green btn-sm" onClick={() => saveRow(selDraft.symbol)} disabled={offline}>Update Rules</button>
              <button className="btn-blue btn-sm"
                onClick={() => setRowDrafts((prev) => ({ ...prev, [selSnap.config.symbol]: selSnap.config }))}>
                Reset
              </button>
            </div>
          </div>

          {/* Price ladder */}
          <div className="card">
            <h3>Price Ladder ({selSnap.config.symbol})</h3>
            <div className="table-wrap" style={{ maxHeight: 280, overflowY: "auto" }}>
              <table>
                <thead>
                  <tr><th>Level</th><th>Sell Price ({RU})</th><th>Buyback Price ({RU})</th><th>Qty</th><th>Status</th><th>Action</th></tr>
                </thead>
                <tbody>
                  {ladder.length === 0 && (
                    <tr><td colSpan={6} className="muted" style={{ textAlign: "center" }}>No ladder levels - set Sell Gap, Sell Qty and Max Sell Qty.</td></tr>
                  )}
                  {ladder.map((lv) => (
                    <tr key={lv.index}>
                      <td className="mono">{lv.index}</td>
                      <td className="mono">{fmt(lv.trigger_price)}</td>
                      <td className="mono">
                        {lv.buyback_trigger_price != null
                          ? fmt(lv.buyback_trigger_price)
                          : fmt(lv.trigger_price - lv.buyback_drop)}
                      </td>
                      <td className="mono">{lv.sell_qty.toLocaleString("en-IN")}</td>
                      <td>{levelPill(lv.state)}</td>
                      <td className="muted">{levelAction(lv.state)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Position & P&L */}
          <div className="card">
            <h3>Position &amp; P&amp;L ({selSnap.config.symbol})</h3>
            <div className="kv"><span>Current Inventory</span><span className="mono">{selSnap.ledger.inventory.toLocaleString("en-IN")}</span></div>
            <div className="kv"><span>Total Sold Qty</span><span className="mono">{selSnap.ledger.total_sell_qty.toLocaleString("en-IN")}</span></div>
            <div className="kv"><span>Total Bought Qty</span><span className="mono">{selSnap.ledger.total_buy_qty.toLocaleString("en-IN")}</span></div>
            <div className="kv"><span>Avg Buy Price ({RU})</span><span className="mono">{fmt(selSnap.ledger.avg_buy_price)}</span></div>
            <div className="kv"><span>Avg Sell Price ({RU})</span><span className="mono">{fmt(selSnap.ledger.avg_sell_price)}</span></div>
            <div className="kv"><span>Unrealized P&amp;L ({RU})</span><span className="mono green">{selUnrealized == null ? "-" : fmt(selUnrealized)}</span></div>
            <div className="kv"><span>Realized P&amp;L ({RU})</span><span className="mono green">{fmt(selSnap.ledger.realized_pnl)}</span></div>
            <div className="kv" style={{ borderBottom: "none", fontWeight: 800 }}>
              <span>Total P&amp;L ({RU})</span>
              <span className="mono green" style={{ fontSize: 16 }}>{fmt(selSnap.ledger.realized_pnl + (selUnrealized ?? 0))}</span>
            </div>
          </div>
        </div>
      )}

      {/* 5. BOTTOM ROW */}
      <div className="grid3">
        {/* Order entry */}
        <div className="card">
          <h3>Order Entry ({selected || "-"})</h3>
          <div style={{ display: "flex", gap: 8, marginBottom: 10 }}>
            <button className={orderSide === "BUY" ? "btn-green" : "btn-dark"} style={{ flex: 1 }} onClick={() => setOrderSide("BUY")}>BUY</button>
            <button className={orderSide === "SELL" ? "btn-red" : "btn-dark"} style={{ flex: 1 }} onClick={() => setOrderSide("SELL")}>SELL</button>
          </div>
          <div className="field" style={{ marginBottom: 8 }}>
            <label>Quantity</label>
            <input type="number" value={orderQty} onChange={(e) => setOrderQty(e.target.value)} />
          </div>
          <div className="field" style={{ marginBottom: 8 }}>
            <label>Price Type</label>
            <select value={priceType} onChange={(e) => setPriceType(e.target.value as "LIMIT" | "MARKET")}>
              <option>LIMIT</option><option>MARKET</option>
            </select>
          </div>
          <div className="field" style={{ marginBottom: 10 }}>
            <label>Price ({RU})</label>
            <input type="number" step="0.05" value={orderPrice} onChange={(e) => setOrderPrice(e.target.value)}
              disabled={priceType === "MARKET"} placeholder={priceType === "MARKET" ? "Market" : ""} />
          </div>
          <button className="btn-green" style={{ width: "100%", marginBottom: 8 }} disabled>
            Place Buy Order
          </button>
          <button className="btn-red" style={{ width: "100%" }} disabled>
            Place Sell Order
          </button>
          <div className="locked-caption">{ICO_LOCK} LIVE ORDERING DISABLED - SARAL API NOT VERIFIED</div>
        </div>

        {/* Orders */}
        <div className="card">
          <h3>Orders (Today)</h3>
          <div className="field" style={{ marginBottom: 8 }}>
            <label>Simulate (paper only) - comma-separated prices for {selected || "-"}</label>
            <div style={{ display: "flex", gap: 6 }}>
              <textarea rows={1} style={{ flex: 1, resize: "vertical" }}
                placeholder="e.g. 2489, 2492, 2490"
                value={simPrices} onChange={(e) => setSimPrices(e.target.value)} />
              <button className="btn-blue btn-sm" onClick={runSimulate} disabled={offline || !selected}>Simulate</button>
            </div>
          </div>
          <div className="table-wrap" style={{ maxHeight: 220, overflowY: "auto" }}>
            <table>
              <thead><tr><th>Time</th><th>Symbol</th><th>Side</th><th>Qty</th><th>Price</th><th>Status</th><th>Filled Qty</th><th>Action</th></tr></thead>
              <tbody>
                {(!state || state.simulated_orders.length === 0) && (
                  <tr><td colSpan={8} className="muted" style={{ textAlign: "center" }}>No orders yet... (live ordering disabled; simulated orders appear here)</td></tr>
                )}
                {state?.simulated_orders.slice().reverse().map((o, i) => (
                  <tr key={i}>
                    <td className="mono">{o.time}</td>
                    <td className="mono">{o.symbol}</td>
                    <td className={o.side === "SELL" ? "red" : "green"}>{o.side}</td>
                    <td className="mono">{o.qty.toLocaleString("en-IN")}</td>
                    <td className="mono">{fmt(o.price)}</td>
                    <td><span className="pill pill-blue">{o.status}</span></td>
                    <td className="mono">{o.filled_qty.toLocaleString("en-IN")}</td>
                    <td className="muted">-</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Trade log */}
        <div className="card">
          <h3>Trade Log (Today)</h3>
          <div className="table-wrap" style={{ maxHeight: 300, overflowY: "auto" }}>
            <table>
              <thead><tr><th>Time</th><th>Symbol</th><th>Side</th><th>Qty</th><th>Price ({RU})</th><th>P&amp;L ({RU})</th></tr></thead>
              <tbody>
                {(!state || state.simulated_trades.length === 0) && (
                  <tr><td colSpan={6} className="muted" style={{ textAlign: "center" }}>No trades yet...</td></tr>
                )}
                {state?.simulated_trades.slice().reverse().map((t, i) => (
                  <tr key={i}>
                    <td className="mono">{t.time}</td>
                    <td className="mono">{t.symbol}</td>
                    <td className={t.side === "SELL" ? "red" : "green"}>{t.side}</td>
                    <td className="mono">{t.qty.toLocaleString("en-IN")}</td>
                    <td className="mono">{fmt(t.price)}</td>
                    <td className="mono green">{fmt(t.pnl)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 6. FOOTER */}
      <div className="card footer">
        <span><span className="dot dot-green" />SARAL API: Not Connected</span>
        <span>Engine: <span className="mono">{state?.engine_status ?? "STOPPED"}</span></span>
        {state?.feed_status === "SIMULATED DEMO FEED" && (
          <span className="pill pill-amber">SIMULATED DEMO FEED</span>
        )}
        <span>Market: <span className="mono">-</span></span>
        <span>Total Stocks: <span className="mono">{totalStocks}</span></span>
        <span>Active: <span className="mono">{activeCount}</span></span>
        <span>Total Inventory Value: <span className="mono">{RU} {fmt(invValue)}</span></span>
        <span>Today&apos;s Realized P&amp;L: <span className="mono green">{RU} {fmt(realizedTotal)}</span></span>
        <span>Today&apos;s Unrealized P&amp;L: <span className="mono">{RU} {anySimLtp ? fmt(simUnrealizedTotal) : "-"}</span>{anySimLtp && <span className="pill pill-amber" style={{ marginLeft: 4, fontSize: 10, padding: "1px 5px" }}>SIM</span>}</span>
      </div>

      <div className="banner-demo">
        Demo / paper-trading template only. No live prices (feed: {state?.market_data ?? "NO FEED"}),
        live ordering is disabled server-side (POST /api/orders returns 403). Nothing real trades here.
      </div>
    </div>
  );
}
