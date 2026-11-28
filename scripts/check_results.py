"""Fail if a fresh run's headline numbers differ from the committed results (reproducibility check)."""
import json
import sys
from pathlib import Path

committed, fresh = Path(sys.argv[1]), Path(sys.argv[2])
if not committed.exists():
    print("no committed results yet; skipping")
    sys.exit(0)
a, b = json.loads(committed.read_text()), json.loads(fresh.read_text())
bad = []
if a["best_model"] != b["best_model"]:
    bad.append(f"best model: committed {a['best_model']}, fresh {b['best_model']}")
for name in a["models"]:
    for part in ("backtest", "test"):
        x, y = a["models"][name][part]["wape"], b["models"][name][part]["wape"]
        tol = 0.02 if "Neural" in name else 0.005          # torch kernels can differ slightly across machines
        if abs(x - y) > tol:
            bad.append(f"{name} {part} WAPE: committed {x:.4f}, fresh {y:.4f}")
print("\n".join(bad) if bad else "fresh run matches committed results")
sys.exit(1 if bad else 0)
