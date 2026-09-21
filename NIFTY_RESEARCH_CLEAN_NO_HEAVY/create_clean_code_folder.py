"""
Script to create a clean, lightweight clone of the entire research folder:
- Excludes all *.parquet files
- Excludes all heavy files (> 5 MB, e.g. giant 133MB CSVs / large resampled data)
- Excludes __pycache__ and temporary artifacts
- Preserves 100% of all Python code, Pine scripts, configs, documentation, registries, and lightweight reports.
"""
import shutil
from pathlib import Path

SRC_ROOT = Path(r"D:\volume testing")
DEST_ROOT = Path(r"D:\volume testing\NIFTY_RESEARCH_CLEAN_NO_HEAVY")

# Folders to skip copying as source (to avoid recursive copying of duplicate clones)
SKIP_FOLDERS = {
    "NIFTY_RESEARCH_CLEAN_NO_HEAVY",
    "nifty_momentum_model_CODE_AND_EXCEL",
    "NIFTY_VOLUME_RESEARCH_PACKAGE",
    "__pycache__",
    ".git",
    ".idea"
}

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB threshold for heavy data files

def copy_clean():
    if DEST_ROOT.exists():
        shutil.rmtree(DEST_ROOT)
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    
    copied_count = 0
    skipped_count = 0
    total_copied_bytes = 0
    
    for item in SRC_ROOT.iterdir():
        if item.name in SKIP_FOLDERS or item.name.startswith("."):
            continue
            
        if item.is_file():
            if item.suffix == ".parquet" or item.stat().st_size > MAX_FILE_SIZE:
                skipped_count += 1
                continue
            dest_file = DEST_ROOT / item.name
            shutil.copy2(item, dest_file)
            copied_count += 1
            total_copied_bytes += item.stat().st_size
            
        elif item.is_dir():
            dest_dir = DEST_ROOT / item.name
            for src_path in item.rglob("*"):
                if "__pycache__" in src_path.parts or any(p.startswith(".") for p in src_path.parts):
                    continue
                
                rel_path = src_path.relative_to(item)
                target_path = dest_dir / rel_path
                
                if src_path.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                elif src_path.is_file():
                    # Skip parquet files and heavy files > 5MB
                    if src_path.suffix == ".parquet" or src_path.stat().st_size > MAX_FILE_SIZE:
                        print(f"  [SKIP HEAVY] {src_path.stat().st_size/(1024*1024):.1f} MB: {src_path.relative_to(SRC_ROOT)}")
                        skipped_count += 1
                        continue
                    
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_path, target_path)
                    copied_count += 1
                    total_copied_bytes += src_path.stat().st_size

    print("\n" + "=" * 75)
    print("  CLEAN PACKAGE CREATED SUCCESSFULLY")
    print("=" * 75)
    print(f"  Destination Path   : {DEST_ROOT}")
    print(f"  Total Files Copied : {copied_count}")
    print(f"  Heavy Files Skipped: {skipped_count}")
    print(f"  Total Package Size : {total_copied_bytes / (1024 * 1024):.2f} MB")
    print("=" * 75)

if __name__ == "__main__":
    copy_clean()
