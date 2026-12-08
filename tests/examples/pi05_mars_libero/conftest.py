"""Make the example's modules importable (they are scripts, not a package)."""

import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "pi05" / "mars" / "libero"
for folder in (EXAMPLE_DIR, EXAMPLE_DIR / "train"):  # the trainers sit in train/
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
