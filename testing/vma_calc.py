import csv
import math

# ── helpers ──────────────────────────────────────────────────────────────────

def nz(x):
    """Pine Script nz() exact behavior."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return float(x)


def sma(values, i, length):
    """Simple moving average of the last `length` values ending at index i."""
    if i < 0:
        return 0.0
    start = max(0, i - length + 1)
    window = values[start:i + 1]
    if not window:
        return 0.0
    return sum(window) / len(window)


def true_range(high, low, close_prev):
    return max(
        high - low,
        abs(high - close_prev),
        abs(low - close_prev)
    )


def compute_vma(close_values, length, k, prefix=""):
    """
    Compute the full VMA step-by-step for a given length/k.
    Returns a dict of lists keyed by the variable names (with prefix).
    """
    n = len(close_values)
    pdm = [0.0] * n
    mdm = [0.0] * n
    pdmS = [0.0] * n
    mdmS = [0.0] * n
    s = [0.0] * n
    pdi = [0.0] * n
    mdi = [0.0] * n
    pdiS = [0.0] * n
    mdiS = [0.0] * n
    d = [0.0] * n
    s1 = [0.0] * n
    eff = [0.0] * n
    iS = [0.0] * n
    hhv = [0.0] * n
    llv = [0.0] * n
    d1 = [0.0] * n
    vI = [0.0] * n
    vma = [0.0] * n
    vmaGreen = [False] * n
    vmaRed = [False] * n
    vmaYellow = [False] * n

    for i in range(n):
        # Step 1: Raw Directional Movement
        if i == 0:
            pdm[i] = 0.0
            mdm[i] = 0.0
        else:
            pdm[i] = max(close_values[i] - close_values[i - 1], 0.0)
            mdm[i] = max(close_values[i - 1] - close_values[i], 0.0)

        # Step 2: Smooth DM
        pdmS[i] = (1.0 - k) * nz(pdmS[i - 1] if i > 0 else 0.0) + k * pdm[i]
        mdmS[i] = (1.0 - k) * nz(mdmS[i - 1] if i > 0 else 0.0) + k * mdm[i]

        # Step 3: Total Movement
        s[i] = pdmS[i] + mdmS[i]

        # Step 4: Directional Indicators
        if s[i] != 0.0:
            pdi[i] = pdmS[i] / s[i]
            mdi[i] = mdmS[i] / s[i]
        else:
            pdi[i] = 0.0
            mdi[i] = 0.0

        # Step 5: Smooth PDI/MDI
        pdiS[i] = (1.0 - k) * nz(pdiS[i - 1] if i > 0 else 0.0) + k * pdi[i]
        mdiS[i] = (1.0 - k) * nz(mdiS[i - 1] if i > 0 else 0.0) + k * mdi[i]

        # Step 6: Efficiency Components
        d[i] = abs(pdiS[i] - mdiS[i])
        s1[i] = pdiS[i] + mdiS[i]

        # Step 7: Raw Efficiency Ratio
        if s1[i] != 0.0:
            eff[i] = d[i] / s1[i]
        else:
            eff[i] = 0.0

        # Step 8: Smooth Efficiency
        iS[i] = (1.0 - k) * nz(iS[i - 1] if i > 0 else 0.0) + k * eff[i]

        # Step 9: Window High/Low over vmalength bars
        window_start = max(0, i - length + 1)
        window = iS[window_start:i + 1]
        hhv[i] = max(window)
        llv[i] = min(window)

        # Step 10: Efficiency Range
        d1[i] = hhv[i] - llv[i]

        # Step 11: Normalized Volatility Index
        if d1[i] != 0.0:
            vI[i] = (iS[i] - llv[i]) / d1[i]
        else:
            vI[i] = 0.0
        if vI[i] < 0.0:
            vI[i] = 0.0
        if vI[i] > 1.0:
            vI[i] = 1.0

        # Step 12: Final VMA
        vma[i] = (1.0 - k * vI[i]) * nz(vma[i - 1] if i > 0 else 0.0) + k * vI[i] * close_values[i]

        # Step 13: VMA Color State
        if i == 0:
            vmaGreen[i] = False
            vmaRed[i] = False
            vmaYellow[i] = False
        else:
            vmaGreen[i] = vma[i] > vma[i - 1]
            vmaRed[i] = vma[i] < vma[i - 1]
            vmaYellow[i] = vma[i] == vma[i - 1]

    return {
        "pdm": pdm, "mdm": mdm, "pdmS": pdmS, "mdmS": mdmS, "s": s,
        "pdi": pdi, "mdi": mdi, "pdiS": pdiS, "mdiS": mdiS,
        "d": d, "s1": s1, "eff": eff, "iS": iS,
        "hhv": hhv, "llv": llv, "d1": d1, "vI": vI, "vma": vma,
        "vmaGreen": vmaGreen, "vmaRed": vmaRed, "vmaYellow": vmaYellow,
    }


# ── load input ─────────────────────────────────────────────────────────────────

INPUT_FILE = "5_6327973585772095109.csv"
OUTPUT_FILE = "vma_output_25m_nifty_aug2026.csv"

rows = []
with open(INPUT_FILE, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

n = len(rows)
bar_index = list(range(n))
datetime = [r["time"] for r in rows]
open_p = [float(r["open"]) for r in rows]
high_p = [float(r["high"]) for r in rows]
low_p = [float(r["low"]) for r in rows]
close_p = [float(r["close"]) for r in rows]
hl2 = [(high_p[i] + low_p[i]) / 2.0 for i in range(n)]

# ── compute user VMA (length=7) ────────────────────────────────────────────────

USER_LEN = 7
USER_K = 1.0 / USER_LEN
user_vma = compute_vma(close_p, USER_LEN, USER_K, "")

# ── compute MD VMA (length=4) ──────────────────────────────────────────────────

MD_LEN = 4
MD_K = 1.0 / MD_LEN
md_vma = compute_vma(close_p, MD_LEN, MD_K, "MD_")

# ── 18 SMA ─────────────────────────────────────────────────────────────────────

maMD = [sma(close_p, i, 18) for i in range(n)]

# ── Micro Dot Supertrend ───────────────────────────────────────────────────────

MD_Multiplier = 1.1
MD_Periods = 10
MD_atr = [0.0] * n
MD_up = [0.0] * n
MD_dn = [0.0] * n
MD_trend = [0] * n

# True range values
tr_values = []
for i in range(n):
    if i == 0:
        tr_values.append(high_p[i] - low_p[i])
    else:
        tr_values.append(true_range(high_p[i], low_p[i], close_p[i - 1]))

MD_atr = [sma(tr_values, i, MD_Periods) for i in range(n)]
MD_up = [hl2[i] - MD_Multiplier * MD_atr[i] for i in range(n)]
MD_dn = [hl2[i] + MD_Multiplier * MD_atr[i] for i in range(n)]

MD_trend[0] = 1  # start with up trend
for i in range(1, n):
    prev_trend = MD_trend[i - 1]
    if prev_trend == -1 and close_p[i] > MD_dn[i - 1]:
        MD_trend[i] = 1
    elif prev_trend == 1 and close_p[i] < MD_up[i - 1]:
        MD_trend[i] = -1
    else:
        MD_trend[i] = prev_trend

# ── signals ────────────────────────────────────────────────────────────────────

microUp = [False] * n
microDown = [False] * n
buySignal = [False] * n
sellSignal = [False] * n
exitSignal = [False] * n
inDateRange = [True] * n

# Strategy position tracking (simulate long/short positions based on signals)
position = 0  # 0 = flat, positive = long, negative = short

for i in range(n):
    microUp[i] = (md_vma["vma"][i] < close_p[i]) and (close_p[i] > maMD[i]) and (MD_trend[i] == 1) and not (md_vma["vma"][i] > close_p[i])
    microDown[i] = (md_vma["vma"][i] > close_p[i]) and (close_p[i] < maMD[i]) and (MD_trend[i] == -1) and not (md_vma["vma"][i] < close_p[i])

    # Entry signals (no existing position)
    if position == 0 and inDateRange[i]:
        if user_vma["vmaGreen"][i] and microUp[i] and not user_vma["vmaYellow"][i]:
            buySignal[i] = True
            position = 1
        elif user_vma["vmaRed"][i] and microDown[i] and not user_vma["vmaYellow"][i]:
            sellSignal[i] = True
            position = -1

    # Exit signals
    exitLong = user_vma["vmaYellow"][i] and position > 0
    exitShort = user_vma["vmaYellow"][i] and position < 0
    if exitLong or exitShort:
        exitSignal[i] = True
        position = 0

# ── output CSV ─────────────────────────────────────────────────────────────────

with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "bar_index", "datetime", "close",
        "pdm", "mdm", "pdmS", "mdmS", "s", "pdi", "mdi", "pdiS", "mdiS",
        "d", "s1", "eff", "iS", "hhv", "llv", "d1", "vI", "vma",
        "vmaGreen", "vmaRed", "vmaYellow",
        "MD_vma", "microUp", "microDown",
        "buySignal", "sellSignal", "exitSignal"
    ])
    for i in range(n):
        writer.writerow([
            bar_index[i], datetime[i], close_p[i],
            user_vma["pdm"][i], user_vma["mdm"][i], user_vma["pdmS"][i], user_vma["mdmS"][i],
            user_vma["s"][i], user_vma["pdi"][i], user_vma["mdi"][i], user_vma["pdiS"][i], user_vma["mdiS"][i],
            user_vma["d"][i], user_vma["s1"][i], user_vma["eff"][i], user_vma["iS"][i],
            user_vma["hhv"][i], user_vma["llv"][i], user_vma["d1"][i], user_vma["vI"][i], user_vma["vma"][i],
            user_vma["vmaGreen"][i], user_vma["vmaRed"][i], user_vma["vmaYellow"][i],
            md_vma["vma"][i], microUp[i], microDown[i],
            buySignal[i], sellSignal[i], exitSignal[i]
        ])

# ── summary ────────────────────────────────────────────────────────────────────

def count_bool(arr):
    return sum(1 for x in arr if x)

print("=" * 60)
print("VMA CALCULATION SUMMARY")
print("=" * 60)
print(f"Input file:        {INPUT_FILE}")
print(f"Output file:       {OUTPUT_FILE}")
print(f"Total bars processed: {n}")
print(f"vmaGreen = True:   {count_bool(user_vma['vmaGreen'])}")
print(f"vmaRed = True:     {count_bool(user_vma['vmaRed'])}")
print(f"vmaYellow = True:  {count_bool(user_vma['vmaYellow'])}")
print(f"Buy signals:       {count_bool(buySignal)}")
print(f"Sell signals:      {count_bool(sellSignal)}")
print(f"Exit signals:      {count_bool(exitSignal)}")
print(f"Bars where d1 == 0: {sum(1 for x in user_vma['d1'] if x == 0.0)}")
print(f"Bars where vI == 0: {sum(1 for x in user_vma['vI'] if x == 0.0)}")
print("=" * 60)
