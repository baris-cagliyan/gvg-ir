"""Environment sanity check for GVG-IR.

Imports every dependency listed in requirements.txt, prints its version, and
reports any missing packages. Also prints the resolved project paths from
config.py so the layout can be sanity-checked from a single command.

Run:
    python src/setup_check.py
"""
from __future__ import annotations

import importlib
import sys
from typing import List, Tuple


PACKAGES: List[Tuple[str, str]] = [
    ("pyterrier", "pyterrier"),
    ("ir_datasets", "ir_datasets"),
    ("sentence_transformers", "sentence_transformers"),
    ("faiss", "faiss"),
    ("transformers", "transformers"),
    ("torch", "torch"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
]


def _version(module) -> str:
    return getattr(module, "__version__", "unknown")


def main() -> int:
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    print("-" * 60)

    missing: List[str] = []
    torch_module = None

    for label, import_name in PACKAGES:
        try:
            mod = importlib.import_module(import_name)
        except Exception as exc:  # noqa: BLE001 - report all import failures
            print(f"  [MISSING] {label}: {exc}")
            missing.append(label)
            continue

        print(f"  [ OK ]    {label}: {_version(mod)}")
        if label == "torch":
            torch_module = mod

    if torch_module is not None:
        try:
            cuda_ok = torch_module.cuda.is_available()
            device_count = torch_module.cuda.device_count() if cuda_ok else 0
            print(f"            torch.cuda.is_available(): {cuda_ok} "
                  f"(devices: {device_count})")
        except Exception as exc:  # noqa: BLE001
            print(f"            torch.cuda check failed: {exc}")

    print("-" * 60)
    try:
        from src import config
    except Exception:
        # Allow direct invocation: `python src/setup_check.py`
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
        from src import config  # type: ignore  # noqa: E402

    print("Project paths:")
    for name in ("ROOT", "DATA_DIR", "INDEX_DIR", "RESULTS_DIR", "FIGURES_DIR",
                 "S1_INDEX_DIR", "S2_INDEX_DIR"):
        print(f"  {name:<14} = {getattr(config, name)}")
    print(f"  DATASET_NAME   = {config.DATASET_NAME}")
    print(f"  CROSS_ENCODER  = {config.CROSS_ENCODER_MODEL}")
    print(f"  BI_ENCODER     = {config.BI_ENCODER_MODEL}")

    print("-" * 60)
    if missing:
        print(f"Environment INCOMPLETE: {len(missing)} missing -> {', '.join(missing)}")
        return 1
    print("Environment OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
