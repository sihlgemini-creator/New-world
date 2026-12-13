"""Index option data files: map trade date (YYYY-MM-DD) -> CSV path.

Option files are named GFDLNFO_OPTIONS_DDMMYYYY.csv inside year/month folders.
We walk the directory once and index by the date embedded in the filename, so
month-folder naming differences (JAN-2019 vs JANUARY 2025 vs April 2026) do not
matter.
"""

import os
import re
import datetime as dt
import pickle


def index_option_files(root, cache_path="option_index.pkl"):
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    idx = {}
    pat = re.compile(r"GFDLNFO_OPTIONS_(\d{2})(\d{2})(\d{4})\.csv$", re.IGNORECASE)
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            m = pat.search(fn)
            if not m:
                continue
            dd, mm, yyyy = m.group(1), m.group(2), m.group(3)
            try:
                d = dt.date(int(yyyy), int(mm), int(dd)).isoformat()
            except ValueError:
                continue
            idx[d] = os.path.join(dirpath, fn)
    with open(cache_path, "wb") as f:
        pickle.dump(idx, f)
    return idx
