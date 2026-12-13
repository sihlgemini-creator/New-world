import os
import pandas as pd

# Check every excel file in workspace
for root, dirs, files in os.walk('.'):
    for f in files:
        if f.endswith('.xlsx') and not f.startswith('~$'):
            p = os.path.join(root, f)
            try:
                xl = pd.ExcelFile(p)
                for s in xl.sheet_names:
                    df = pd.read_excel(xl, sheet_name=s)
                    # search for entry price 36.8 on 2026-08-20
                    mask = df.astype(str).apply(lambda r: ('2026-08-20' in str(r.values) and '36.8' in str(r.values)), axis=1)
                    if mask.any():
                        print(f"Found in {p} [{s}], total rows={len(df)}")
            except Exception:
                pass
