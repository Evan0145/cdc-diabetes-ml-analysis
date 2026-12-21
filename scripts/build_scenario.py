"""Reproduce the first CatBoost fold in study 03 for the local scenario viewer."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def build():
    x = pd.read_csv(ROOT / "data/cdc_diabetes_891.csv").drop(columns="ID")
    y = x.pop("Diabetes_binary")
    train, test = next(StratifiedKFold(5, shuffle=True, random_state=42).split(x,y))
    model = CatBoostClassifier(iterations=150, depth=6, learning_rate=.05, random_seed=42,
                               thread_count=4, verbose=False, allow_writing_files=False)
    model.fit(x.iloc[train], y.iloc[train], sample_weight=compute_sample_weight("balanced",y.iloc[train]))
    ref = pd.read_parquet(RESULTS/"predictions/classification_oof.parquet",
        filters=[("模型","==","CatBoost"),("折","==",1)]).sort_values("row_id")
    np.testing.assert_array_equal(test,ref.row_id)
    np.testing.assert_allclose(model.predict_proba(x.iloc[test])[:,1],ref.分數,rtol=0,atol=1e-12)
    centers = pd.read_csv(RESULTS/"tables/cluster_centers.csv",index_col=0).sort_index()
    scaler = StandardScaler().fit(x[centers.columns])
    out = RESULTS / "models"
    out.mkdir(exist_ok=True)
    model.save_model(str(out/"catboost_fold1.cbm"))
    meta = dict(features=list(x), cluster_features=list(centers.columns),
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), centers=centers.values.tolist())
    (out/"scenario.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print("PASS",len(train),"train",len(test),"match OOF")


if __name__=="__main__":
    build()
