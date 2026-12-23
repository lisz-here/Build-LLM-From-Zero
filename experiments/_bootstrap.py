import sys
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPERIMENTS_DIR.parent
SRC_DIR = PROJECT_DIR / "src"

for path in (SRC_DIR, EXPERIMENTS_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
