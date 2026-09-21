import csv
import openpyxl
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font

INPUT_FILE = "5_6327973585772095109.csv"
OUTPUT_FILE = "vma_output_25m_nifty_aug2026.xlsx"

USER_LEN = 7
USER_K = 1.0 / USER_LEN
MD_LEN = 4
MD_K = 1.0 / MD_LEN
MD_MULT = 1.1
MD_PER = 10
MA_LEN = 18

# Read CSV
rows = []
with open(INPUT_FILE, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

n = len(rows)

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "VMA_25m_Nifty"

# ── Headers ──────────────────────────────────────────────────────────────────
headers = [
    "bar_index", "datetime", "open", "high", "low", "close",
    "hl2", "tr", "ATR10", "UP", "DN", "trend",
    "pdm", "mdm", "pdmS", "mdmS", "s", "pdi", "mdi",
    "pdiS", "mdiS", "d", "s1", "eff", "iS", "hhv", "llv", "d1", "vI", "vma",
    "vmaGreen", "vmaRed", "vmaYellow",
    "ma18", "MD_vma", "microUp", "microDown",
    "buySignal", "sellSignal", "exitSignal"
]

for col, h in enumerate(headers, 1):
    c = ws.cell(row=1, column=col, value=h)
    c.font = Font(bold=True)

# Constants in out-of-data cells (data columns are A:AN, so use AP1 and beyond)
K_USER_CELL = "AP1"
ws[K_USER_CELL] = USER_K
ws[K_USER_CELL].number_format = "0.0000000000"
ws["AQ1"] = "USER_K"
KU = "$AP$1"

# ── Static data ────────────────────────────────────────────────────────────────
for i, row in enumerate(rows):
    r = i + 2
    ws.cell(row=r, column=1, value=i)
    ws.cell(row=r, column=2, value=row["time"])
    ws.cell(row=r, column=3, value=float(row["open"]))
    ws.cell(row=r, column=4, value=float(row["high"]))
    ws.cell(row=r, column=5, value=float(row["low"]))
    ws.cell(row=r, column=6, value=float(row["close"]))

# ── Helpers ────────────────────────────────────────────────────────────────────

def col_letter(name):
    return get_column_letter(headers.index(name) + 1)

C = {h: col_letter(h) for h in headers}
KU = "$AP$1"

# Supertrend helpers
for i in range(n):
    r = i + 2
    ws.cell(row=r, column=7, value=f"=(D{r}+E{r})/2")  # hl2
    if i == 0:
        ws.cell(row=r, column=8, value=f"=D{r}-E{r}")  # tr
    else:
        ws.cell(row=r, column=8, value=f"=MAX(D{r}-E{r},ABS(D{r}-F{r-1}),ABS(E{r}-F{r-1}))")
    # ATR10
    start = max(2, r - MD_PER + 1)
    ws.cell(row=r, column=9, value=f"=AVERAGE(H{start}:H{r})")
    # UP = hl2 - 1.1 * ATR10
    ws.cell(row=r, column=10, value=f"=G{r}-1.1*I{r}")
    # DN = hl2 + 1.1 * ATR10
    ws.cell(row=r, column=11, value=f"=G{r}+1.1*I{r}")
    # trend
    if i == 0:
        ws.cell(row=r, column=12, value=1)
    else:
        ws.cell(row=r, column=12,
                value=f"=IF(AND(L{r-1}=-1,F{r}>K{r-1}),1,IF(AND(L{r-1}=1,F{r}<J{r-1}),-1,L{r-1}))")

# User VMA (length=7)
for i in range(n):
    r = i + 2
    # pdm
    if i == 0:
        ws.cell(row=r, column=13, value=0)
    else:
        ws.cell(row=r, column=13, value=f"=MAX(F{r}-F{r-1},0)")
    # mdm
    if i == 0:
        ws.cell(row=r, column=14, value=0)
    else:
        ws.cell(row=r, column=14, value=f"=MAX(F{r-1}-F{r},0)")
    # pdmS
    if i == 0:
        ws.cell(row=r, column=15, value=0)
    else:
        ws.cell(row=r, column=15, value=f"=(1-{KU})*O{r-1}+{KU}*M{r}")
    # mdmS
    if i == 0:
        ws.cell(row=r, column=16, value=0)
    else:
        ws.cell(row=r, column=16, value=f"=(1-{KU})*P{r-1}+{KU}*N{r}")
    # s
    ws.cell(row=r, column=17, value=f"=O{r}+P{r}")
    # pdi
    ws.cell(row=r, column=18, value=f"=IF(Q{r}=0,0,O{r}/Q{r})")
    # mdi
    ws.cell(row=r, column=19, value=f"=IF(Q{r}=0,0,P{r}/Q{r})")
    # pdiS
    if i == 0:
        ws.cell(row=r, column=20, value=0)
    else:
        ws.cell(row=r, column=20, value=f"=(1-{KU})*T{r-1}+{KU}*R{r}")
    # mdiS
    if i == 0:
        ws.cell(row=r, column=21, value=0)
    else:
        ws.cell(row=r, column=21, value=f"=(1-{KU})*U{r-1}+{KU}*S{r}")
    # d
    ws.cell(row=r, column=22, value=f"=ABS(T{r}-U{r})")
    # s1
    ws.cell(row=r, column=23, value=f"=T{r}+U{r}")
    # eff
    ws.cell(row=r, column=24, value=f"=IF(W{r}=0,0,V{r}/W{r})")
    # iS
    if i == 0:
        ws.cell(row=r, column=25, value=0)
    else:
        ws.cell(row=r, column=25, value=f"=(1-{KU})*X{r-1}+{KU}*Y{r}")
    # hhv (last 7 iS values)
    window_start = max(2, r - USER_LEN + 1)
    ws.cell(row=r, column=26, value=f"=MAX(X{window_start}:X{r})")
    # llv
    ws.cell(row=r, column=27, value=f"=MIN(X{window_start}:X{r})")
    # d1
    ws.cell(row=r, column=28, value=f"=Z{r}-AA{r}")
    # vI
    ws.cell(row=r, column=29, value=f"=IF(AB{r}=0,0,MAX(0,MIN(1,(X{r}-AA{r})/AB{r})))")
    # vma
    if i == 0:
        ws.cell(row=r, column=30, value=0)
    else:
        ws.cell(row=r, column=30, value=f"=(1-{KU}*AC{r})*AD{r-1}+{KU}*AC{r}*F{r}")
    # vma colors
    if i == 0:
        ws.cell(row=r, column=31, value=False)
        ws.cell(row=r, column=32, value=False)
        ws.cell(row=r, column=33, value=False)
    else:
        ws.cell(row=r, column=31, value=f"=AD{r}>AD{r-1}")
        ws.cell(row=r, column=32, value=f"=AD{r}<AD{r-1}")
        ws.cell(row=r, column=33, value=f"=AD{r}=AD{r-1}")

# 18 SMA
for i in range(n):
    r = i + 2
    start = max(2, r - MA_LEN + 1)
    ws.cell(row=r, column=34, value=f"=AVERAGE(F{start}:F{r})")

# MD_VMA helper sheet
ws2 = wb.create_sheet("MD_VMA")
md_headers = [
    "bar_index", "close", "MD_pdm", "MD_mdm", "MD_pdmS", "MD_mdmS", "MD_s",
    "MD_pdi", "MD_mdi", "MD_pdiS", "MD_mdiS", "MD_d", "MD_s1", "MD_eff",
    "MD_iS", "MD_hhv", "MD_llv", "MD_d1", "MD_vI", "MD_vma"
]
for col, h in enumerate(md_headers, 1):
    c = ws2.cell(row=1, column=col, value=h)
    c.font = Font(bold=True)

ws2["AP1"] = MD_K
ws2["AP1"].number_format = "0.0000000000"
ws2["AQ1"] = "MD_K"
KM = "$AP$1"

for i, row in enumerate(rows):
    r = i + 2
    ws2.cell(row=r, column=1, value=i)
    ws2.cell(row=r, column=2, value=float(row["close"]))
    if i == 0:
        ws2.cell(row=r, column=3, value=0)
        ws2.cell(row=r, column=4, value=0)
    else:
        ws2.cell(row=r, column=3, value=f"=MAX(B{r}-B{r-1},0)")
        ws2.cell(row=r, column=4, value=f"=MAX(B{r-1}-B{r},0)")
    if i == 0:
        ws2.cell(row=r, column=5, value=0)
        ws2.cell(row=r, column=6, value=0)
    else:
        ws2.cell(row=r, column=5, value=f"=(1-{KM})*E{r-1}+{KM}*C{r}")
        ws2.cell(row=r, column=6, value=f"=(1-{KM})*F{r-1}+{KM}*D{r}")
    ws2.cell(row=r, column=7, value=f"=E{r}+F{r}")
    ws2.cell(row=r, column=8, value=f"=IF(G{r}=0,0,E{r}/G{r})")
    ws2.cell(row=r, column=9, value=f"=IF(G{r}=0,0,F{r}/G{r})")
    if i == 0:
        ws2.cell(row=r, column=10, value=0)
        ws2.cell(row=r, column=11, value=0)
    else:
        ws2.cell(row=r, column=10, value=f"=(1-{KM})*J{r-1}+{KM}*H{r}")
        ws2.cell(row=r, column=11, value=f"=(1-{KM})*K{r-1}+{KM}*I{r}")
    ws2.cell(row=r, column=12, value=f"=ABS(J{r}-K{r})")
    ws2.cell(row=r, column=13, value=f"=J{r}+K{r}")
    ws2.cell(row=r, column=14, value=f"=IF(M{r}=0,0,L{r}/M{r})")
    if i == 0:
        ws2.cell(row=r, column=15, value=0)
    else:
        ws2.cell(row=r, column=15, value=f"=(1-{KM})*O{r-1}+{KM}*N{r}")
    md_window_start = max(2, r - MD_LEN + 1)
    ws2.cell(row=r, column=16, value=f"=MAX(O{md_window_start}:O{r})")
    ws2.cell(row=r, column=17, value=f"=MIN(O{md_window_start}:O{r})")
    ws2.cell(row=r, column=18, value=f"=P{r}-Q{r}")
    ws2.cell(row=r, column=19, value=f"=IF(R{r}=0,0,MAX(0,MIN(1,(O{r}-Q{r})/R{r})))")
    if i == 0:
        ws2.cell(row=r, column=20, value=0)
    else:
        ws2.cell(row=r, column=20, value=f"=(1-{KM}*S{r})*T{r-1}+{KM}*S{r}*B{r}")

# Pull MD_vma into main sheet
for i in range(n):
    r = i + 2
    ws.cell(row=r, column=35, value=f"='MD_VMA'!T{r}")

# microUp / microDown
for i in range(n):
    r = i + 2
    ws.cell(row=r, column=36, value=f"=AND(AI{r}<F{r},F{r}>AH{r},L{r}=1,NOT(AI{r}>F{r}))")
    ws.cell(row=r, column=37, value=f"=AND(AI{r}>F{r},F{r}<AH{r},L{r}=-1,NOT(AI{r}<F{r}))")

# Signals (raw conditions)
for i in range(n):
    r = i + 2
    ws.cell(row=r, column=38, value=f"=AND(AE{r},AJ{r},NOT(AG{r}))")
    ws.cell(row=r, column=39, value=f"=AND(AF{r},AK{r},NOT(AG{r}))")
    ws.cell(row=r, column=40, value=f"=AG{r}")

# Save
wb.save(OUTPUT_FILE)
print(f"Excel file saved: {OUTPUT_FILE}")
print(f"Bars: {n}")
print("Sheets:", wb.sheetnames)
