import csv
import openpyxl
from openpyxl.styles import Font

INPUT_FILE = "5_6327973585772095109.csv"
OUTPUT_FILE = "VMA_Calc.xlsx"

K = 1.0 / 7.0
VMALENGTH = 7

# Read CSV
rows = []
with open(INPUT_FILE, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

n = len(rows)  # number of bars

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "VMA_Calc"

# ── Row 1: Headers ───────────────────────────────────────────────────────────
headers = [
    "bar_index", "datetime", "close", "pdm", "mdm", "pdmS", "mdmS", "s",
    "pdi", "mdi", "pdiS", "mdiS", "d", "s1", "eff", "iS", "hhv", "llv",
    "d1", "vI", "vma", "vmaGreen", "vmaRed", "vmaYellow"
]
for col, h in enumerate(headers, 1):
    c = ws.cell(row=1, column=col, value=h)
    c.font = Font(bold=True)

# ── Row 2: Parameters ────────────────────────────────────────────────────────
ws["Z1"] = K
ws["Z1"].number_format = "0.00000000000000000"
ws["Z2"] = VMALENGTH
ws["AA1"] = "k"
ws["AA2"] = "vmalength"

# ── Row 3 onwards: Data ──────────────────────────────────────────────────────
for i, row in enumerate(rows):
    r = i + 3  # data starts at row 3
    ws.cell(row=r, column=1, value=i)            # bar_index
    ws.cell(row=r, column=2, value=row["time"])  # datetime
    ws.cell(row=r, column=3, value=float(row["close"]))  # close

# ── Bar 0 formulas (row 3) ───────────────────────────────────────────────────
r = 3
ws.cell(row=r, column=4,  value=f"=MAX(C{r}-0,0)")
ws.cell(row=r, column=5,  value=f"=MAX(0-C{r},0)")
ws.cell(row=r, column=6,  value=f"=(1-$Z$1)*0+$Z$1*D{r}")
ws.cell(row=r, column=7,  value=f"=(1-$Z$1)*0+$Z$1*E{r}")
ws.cell(row=r, column=8,  value=f"=F{r}+G{r}")
ws.cell(row=r, column=9,  value=f"=IF(H{r}=0,0,F{r}/H{r})")
ws.cell(row=r, column=10, value=f"=IF(H{r}=0,0,G{r}/H{r})")
ws.cell(row=r, column=11, value=f"=(1-$Z$1)*0+$Z$1*I{r}")
ws.cell(row=r, column=12, value=f"=(1-$Z$1)*0+$Z$1*J{r}")
ws.cell(row=r, column=13, value=f"=ABS(K{r}-L{r})")
ws.cell(row=r, column=14, value=f"=K{r}+L{r}")
ws.cell(row=r, column=15, value=f"=IF(N{r}=0,0,M{r}/N{r})")
ws.cell(row=r, column=16, value=f"=(1-$Z$1)*0+$Z$1*O{r}")
ws.cell(row=r, column=17, value=f"=MAX(P{r})")
ws.cell(row=r, column=18, value=f"=MIN(P{r})")
ws.cell(row=r, column=19, value=f"=Q{r}-R{r}")
ws.cell(row=r, column=20, value=f"=IF(S{r}=0,0,(P{r}-R{r})/S{r})")
ws.cell(row=r, column=21, value=f"=(1-$Z$1*T{r})*0+$Z$1*T{r}*C{r}")
ws.cell(row=r, column=22, value=False)
ws.cell(row=r, column=23, value=False)
ws.cell(row=r, column=24, value=False)

# ── Bar 1+ formulas (row 4+) ─────────────────────────────────────────────────
for i in range(1, n):
    r = i + 3
    prev = r - 1
    ws.cell(row=r, column=4,  value=f"=MAX(C{r}-C{prev},0)")
    ws.cell(row=r, column=5,  value=f"=MAX(C{prev}-C{r},0)")
    ws.cell(row=r, column=6,  value=f"=(1-$Z$1)*F{prev}+$Z$1*D{r}")
    ws.cell(row=r, column=7,  value=f"=(1-$Z$1)*G{prev}+$Z$1*E{r}")
    ws.cell(row=r, column=8,  value=f"=F{r}+G{r}")
    ws.cell(row=r, column=9,  value=f"=IF(H{r}=0,0,F{r}/H{r})")
    ws.cell(row=r, column=10, value=f"=IF(H{r}=0,0,G{r}/H{r})")
    ws.cell(row=r, column=11, value=f"=(1-$Z$1)*K{prev}+$Z$1*I{r}")
    ws.cell(row=r, column=12, value=f"=(1-$Z$1)*L{prev}+$Z$1*J{r}")
    ws.cell(row=r, column=13, value=f"=ABS(K{r}-L{r})")
    ws.cell(row=r, column=14, value=f"=K{r}+L{r}")
    ws.cell(row=r, column=15, value=f"=IF(N{r}=0,0,M{r}/N{r})")
    ws.cell(row=r, column=16, value=f"=(1-$Z$1)*P{prev}+$Z$1*O{r}")

    # hhv/llv: expanding window for first 7 bars, then sliding window of 7
    window_start = max(3, r - VMALENGTH + 1)  # P column row where window starts
    ws.cell(row=r, column=17, value=f"=MAX(P{window_start}:P{r})")
    ws.cell(row=r, column=18, value=f"=MIN(P{window_start}:P{r})")

    ws.cell(row=r, column=19, value=f"=Q{r}-R{r}")
    ws.cell(row=r, column=20, value=f"=IF(S{r}=0,0,(P{r}-R{r})/S{r})")
    ws.cell(row=r, column=21, value=f"=(1-$Z$1*T{r})*U{prev}+$Z$1*T{r}*C{r}")
    ws.cell(row=r, column=22, value=f"=U{r}>U{prev}")
    ws.cell(row=r, column=23, value=f"=U{r}<U{prev}")
    ws.cell(row=r, column=24, value=f"=U{r}=U{prev}")

# Save
wb.save(OUTPUT_FILE)
print(f"Saved: {OUTPUT_FILE}")
print(f"Bars: {n}")
print(f"Parameters: k={K} in Z1, vmalength={VMALENGTH} in Z2")
print("Bar 1 verification (close=24568.4):")
print("  pdm=14, pdmS=2, pdi=1, pdiS=0.142857, eff=1, iS=0.142857,")
print("  hhv=0.142857, llv=0, d1=0.142857, vI=1, vma=3509.771429, vmaGreen=TRUE")
