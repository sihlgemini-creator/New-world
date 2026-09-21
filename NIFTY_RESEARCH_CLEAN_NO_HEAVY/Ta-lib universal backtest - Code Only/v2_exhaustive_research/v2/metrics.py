"""V2 metrics — same definitions as the audited V1 metric set, fresh code."""
import numpy as np

REASON = {0: "tp", 1: "sl", 2: "squareoff", 3: "eod_lastbar", 4: "max_hold",
          5: "exit_signal", 6: "time_exit"}


def metrics(rec):
    m = {"trades": 0}
    if rec is None or len(rec) == 0:
        return m
    pts = rec[:, 5]; mfe = rec[:, 6]; mae = rec[:, 7]
    wins = pts > 0; losses = pts < 0
    m["trades"] = len(rec)
    m["wins"] = int(wins.sum()); m["losses"] = int(losses.sum())
    m["win_rate"] = float(wins.mean())
    m["avg_points"] = float(pts.mean())
    m["median_points"] = float(np.median(pts))
    m["total_points"] = float(pts.sum())
    gw = pts[wins].sum(); gl = -pts[losses].sum()
    m["profit_factor"] = float(gw / gl) if gl > 0 else float("inf")
    m["avg_win"] = float(pts[wins].mean()) if wins.any() else 0.0
    m["avg_loss"] = float(pts[losses].mean()) if losses.any() else 0.0
    m["expectancy"] = float(pts.mean())
    eq = np.cumsum(pts)
    peak = np.maximum.accumulate(eq)
    m["max_dd"] = float((peak - eq).max()) if len(eq) else 0.0
    m["mfe_avg"] = float(mfe.mean()); m["mae_avg"] = float(mae.mean())
    m["pct_tp"] = float((rec[:, 8] == 0).mean())
    m["pct_sl"] = float((rec[:, 8] == 1).mean())
    m["forced_exit_pct"] = float((rec[:, 8] >= 2).mean() - (rec[:, 8] == 5).mean()
                                 - (rec[:, 8] == 6).mean())
    for d, tag in ((1, "long"), (-1, "short")):
        sel = rec[:, 2] == d
        if sel.any():
            m[f"{tag}_trades"] = int(sel.sum())
            m[f"{tag}_win_rate"] = float((pts[sel] > 0).mean())
        else:
            m[f"{tag}_trades"] = 0
    maxcl = cur = 0
    for w in wins:
        cur = 0 if w else cur + 1
        maxcl = max(maxcl, cur)
    m["max_consec_losses"] = int(maxcl)
    hold = rec[:, 10] - rec[:, 11]
    m["avg_hold_min"] = float(np.mean(hold))
    for q in (5, 25, 75, 95):
        m[f"pts_p{q}"] = float(np.percentile(pts, q))
    if len(pts) > 30 and pts.std() > 0:
        m["sharpe_trade"] = float(pts.mean() / pts.std())
    return m


def score(m, min_trades=100, freq_ref=480.0):
    """Frequency-first screening score (800-trade objective drives freq_ref)."""
    if m.get("trades", 0) < min_trades:
        return -1e9
    exp = m["expectancy"]
    pf = min(m["profit_factor"], 3.0)
    dd_pen = 1.0 / (1.0 + m["max_dd"] / 1500.0)
    freq = min(m["trades"] / freq_ref, 1.5) ** 0.5
    return exp * pf * dd_pen * freq
