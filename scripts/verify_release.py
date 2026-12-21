"""Offline acceptance checks for the integrated dashboard and its data."""
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard_integrated"
sys.path.insert(0, str(APP))
from scenario import read_model, infer
from prepare_data import CSV, validate


def check_model():
    validate(CSV.read_bytes())
    raw = pd.read_csv(CSV).drop(columns=["ID", "Diabetes_binary"])
    model, meta = read_model()
    scores, groups = infer(model, meta, raw)
    folder = ROOT / "results/predictions"
    reference = pd.read_parquet(folder / "classification_oof.parquet",
                                filters=[("模型", "==", "CatBoost"), ("折", "==", 1)])
    assert len(reference) == 50736
    np.testing.assert_allclose(scores[reference.row_id], reference.分數, rtol=0, atol=1e-12)
    assigned = pd.read_parquet(folder / "cluster_assignments.parquet")
    np.testing.assert_array_equal(groups[assigned.row_id], assigned.cluster)
    print("PASS scenario scores and clusters", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run tests without -O")
    os.chdir(ROOT)
    check_model()
    # A fresh process prevents Streamlit from reusing modules or cached widgets.
    for script in [ROOT/"scripts/verify_phase2.py", APP/"verify_budget.py", APP/"verify.py"]:
        subprocess.run([sys.executable, "-X", "utf8", "-u", str(script)], check=True)
    print("PASS release")

