"""Strategy metrics from simulator trade records (numpy, fast)."""
import numpy as np

REASON = {0: "tp", 1: "sl", 2: "squareoff", 3: "eod_lastbar", 4: "max_hold"}


def metrics(rec, days=None):
    """rec: (n,13) array from sim. Returns flat dict."""
    m = {"trades": 0}
    if rec is None or len(rec) == 0:
        return m
    pts = rec[:, 5]
    mfe, mae = rec[:, 6], rec[:, 7]
    wins = pts > 0
    losses = pts < 0
    m["trades"] = len(rec)
    m["wins"] = int(wins.sum())
    m["losses"] = int(losses.sum())
    m["win_rate"] = float(wins.mean())
    m["avg_points"] = float(pts.mean())
    m["median_points"] = float(np.median(pts))
    m["total_points"] = float(pts.sum())
    gw = pts[wins].sum()
    gl = -pts[losses].sum()
    m["profit_factor"] = float(gw / gl) if gl > 0 else float("inf")
    m["avg_win"] = float(pts[wins].mean()) if wins.any() else 0.0
    m["avg_loss"] = float(pts[losses].mean()) if losses.any() else 0.0
    m["expectancy"] = float(pts.mean())
    eq = np.cumsum(pts)
    peak = np.maximum.accumulate(eq)
    m["max_dd"] = float((peak - eq).max()) if len(eq) else 0.0
    m["recovery_factor"] = float(eq[-1] / m["max_dd"]) if m["max_dd"] > 0 else float("inf")
    m["mfe_avg"] = float(mfe.mean()); m["mfe_med"] = float(np.median(mfe))
    m["mae_avg"] = float(mae.mean()); m["mae_med"] = float(np.median(mae))
    for th in (20, 30, 40, 50, 60, 70):
        m[f"p_mfe_{th}"] = float((mfe >= th).mean())
    m["forced_exit_pct"] = float((rec[:, 8] >= 2).mean())
    m["pct_tp"] = float((rec[:, 8] == 0).mean())
    m["pct_sl"] = float((rec[:, 8] == 1).mean())
    # long/short
    for d, tag in ((1, "long"), (-1, "short")):
        sel = rec[:, 2] == d
        if sel.any():
            p = pts[sel]
            m[f"{tag}_trades"] = int(sel.sum())
            m[f"{tag}_win_rate"] = float((p > 0).mean())
            m[f"{tag}_avg_points"] = float(p.mean())
        else:
            m[f"{tag}_trades"] = 0
    # consecutive losses
    maxcl = cur = 0
    for w in wins:
        cur = 0 if w else cur + 1
        maxcl = max(maxcl, cur)
    m["max_consec_losses"] = int(maxcl)
    # holding minutes (exit bar - entry bar in minutes approx via minute fields)
    hold = (rec[:, 10] - rec[:, 11])
    m["avg_hold_min"] = float(np.mean(hold))
    # percentiles
    for q in (5, 25, 75, 95):
        m[f"pts_p{q}"] = float(np.percentile(pts, q))
    # sharpe on per-trade basis (meaningful only with many trades)
    if len(pts) > 30 and pts.std() > 0:
        m["sharpe_trade"] = float(pts.mean() / pts.std())
    return m


def screen_score(m, min_trades=150):
    """Frequency-aware composite screening score (train segment).
    Explicitly rewards large valid trade samples per docs/08 §10."""
    if m.get("trades", 0) < min_trades:
        return -1e9
    exp = m["expectancy"]
    pf = min(m["profit_factor"], 3.0)
    dd_pen = 1.0 / (1.0 + m["max_dd"] / 1000.0)
    freq = min(m["trades"] / 1000.0, 1.5) ** 0.5
    return exp * pf * dd_pen * freq
