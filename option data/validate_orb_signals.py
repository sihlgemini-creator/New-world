import pandas as pd
s = pd.read_csv("orb_signals_2024_2026.csv", parse_dates=["signal_time","exit_time"])
s["date"]=pd.to_datetime(s["date"]).dt.date
assert int(((s.side=="CE") & ~(s.entry_price > s.orb_high)).sum()) == 0
assert int(((s.side=="PE") & ~(s.entry_price < s.orb_low)).sum()) == 0
spot = pd.read_csv("NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_1M_2024_2026.csv", parse_dates=["Datetime"])
spot["date"]=spot.Datetime.dt.date
wickonly=0
for _,r in s.iterrows():
    day=spot[spot.date==r.date]
    pre=day[day.Datetime < r.signal_time]
    if r.side=="CE":
        if (pre.High>r.orb_high).any() and not (pre.Close>r.orb_high).any(): wickonly+=1
    else:
        if (pre.Low<r.orb_low).any() and not (pre.Close<r.orb_low).any(): wickonly+=1
    bar=day[day.Datetime==r.signal_time]
    assert abs(bar.Close.iloc[0]-r.entry_price)<1e-6, r.signal_time
print("entry-close asserts OK; entry prices match 1m bar closes")
print("signals correctly delayed after a prior wick-only break:", wickonly)
print("max signals per day:", s.groupby("date").size().max())
print("total signals:", len(s))
