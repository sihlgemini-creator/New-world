"""Reporting: writes all spec-section-13 outputs into results/."""
from pathlib import Path

import numpy as np
import pandas as pd


def _write_xlsx(path, sheets):
    """sheets: {sheet_name: DataFrame}. Falls back to CSVs if no engine."""
    try:
        import openpyxl  # noqa: F401
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            for name, df in sheets.items():
                df.to_excel(xw, sheet_name=name[:31], index=False)
        return
    except Exception:
        for name, df in sheets.items():
            df.to_csv(Path(path).with_suffix(f".{name}.csv"), index=False)


def fmt_ts_cols(df):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].astype(str)
    return out


def write_baseline_report(path, cfg, met, trades, sig, dir_mets, label="gross"):
    sheets = {
        "Config": pd.DataFrame([{"param": k, "value": str(v)} for k, v in cfg.items()]),
        "Signals": fmt_ts_cols(sig),
        "Trades": fmt_ts_cols(trades),
        "Metrics": pd.DataFrame([{"metric": k, "value": str(v)} for k, v in met.items()]),
        "ByDirection": pd.DataFrame([
            {"side": s, **{k: str(v) for k, v in m.items()}} for s, m in dir_mets.items()]),
        "ExitReasons": pd.DataFrame(
            [{"exit_reason": k, "count": v}
             for k, v in met.get("exit_reason_counts", {}).items()]),
    }
    sheets["Metrics"].insert(0, "pnl_label", label)
    _write_xlsx(path, sheets)


def write_optimization_results(path, results_df):
    _write_xlsx(path, {"AllConfigs": results_df})


def write_top20(path, top_df, fm_summary=None):
    sheets = {"Top20": top_df}
    if fm_summary is not None:
        sheets["ForwardMovement"] = fm_summary
    _write_xlsx(path, sheets)


def write_robustness(path, by_year, by_tod, folds_df, oos_metrics, oos_n_trades,
                     stability_df=None):
    sheets = {
        "ByYear": by_year,
        "ByTimeOfDay": by_tod,
        "WalkForwardFolds": folds_df,
        "FinalOOS": pd.DataFrame([{"metric": k, "value": str(v)}
                                  for k, v in (oos_metrics or {}).items()] + [
                                  {"metric": "oos_trade_count", "value": oos_n_trades}]),
    }
    if stability_df is not None:
        sheets["NeighborhoodStability"] = stability_df
    _write_xlsx(path, sheets)


def optimization_summary_txt(path, sections):
    """sections: list of (heading, list-of-lines)."""
    lines = []
    for h, body in sections:
        lines.append(h)
        lines.append("=" * 60)
        lines += [f"  {b}" for b in body]
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def data_quality_report(path, lines):
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
