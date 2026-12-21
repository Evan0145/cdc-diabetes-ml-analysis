"""Execute the eight local research notebooks and export their actual results."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOKS = sorted(p for p in (ROOT / "notebooks").rglob("*.ipynb")
               if ".ipynb_checkpoints" not in p.parts)
RESULTS = ROOT / "results"
if __name__ == "__main__" and len(sys.argv) == 1:
    if len(BOOKS) != 8:
        raise ValueError(f"預期 8 份研究 Notebook，實際找到 {len(BOOKS)} 份。")
    for i in (6, 8, 5, 7, 1, 2, 3, 4):
        subprocess.run([sys.executable, "-X", "utf8", "-u", __file__, str(i)], check=True)
    sys.exit()

import json
import base64
import io
from contextlib import redirect_stdout
from importlib.metadata import version

os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import IPython.display


def table(name, data):
    data.to_csv(RESULTS / "tables" / (name + ".csv"), encoding="utf-8-sig", index=False)


def prediction(name, data):
    data.to_parquet(RESULTS / "predictions" / (name + ".parquet"), index=False)


def export(i, ns):
    def get(*keys):
        return [ns[k] for k in keys]

    if i == 1:
        table("dataset_summary", ns["quality"].rename("數量").rename_axis("項目").reset_index())
        table("labels", ns["counts"].rename("人數").reset_index())
        table("descriptive", ns["df"].describe().T.rename_axis("欄位").reset_index())
        table("versions", pd.DataFrame([(p,version(p)) for p in
              "numpy pandas matplotlib seaborn scikit-learn lightgbm catboost xgboost pyarrow".split()],
              columns=["package","version"]))
    if i in (2,3):
        train, test, y, raw = get("X_train","X_test","y_test","df_raw")
        assert train.index.intersection(test.index).empty and y.index.equals(test.index)
        assert y.name not in train and "ID" not in train
        if i == 2:
            np.testing.assert_allclose(ns["scaler"].mean_, train.mean())
            table("classification_metrics",ns["results"])
            table("threshold_analysis",ns["th_df"])
            table("feature_importance",pd.DataFrame(dict(feature=train.columns,
                  importance=ns["rf_bal"].feature_importances_)))
            data = pd.DataFrame(dict(row_id=test.index, actual=y.to_numpy()))
            for name in ("base","lr","rf"):
                data[name] = ns["y_prob_"+name]
                data[name+"_pred"] = ns["y_pred_"+name]
            prediction("classification_holdout",data)
        else:
            table("regression_metrics",ns["reg_results"])
            table("regression_errors",ns["error_summary"].reset_index())
            table("coefficients",ns["lr_coef"])
            # HW2 resets the filtered index. Restore original zero-based CSV positions.
            ids = raw.index[raw.BMI.between(15,60)]
            data = pd.DataFrame(dict(row_id=ids[test.index],actual=y.to_numpy()))
            for key in ("lr","dt_of","dt_pr","rf"):
                data[key] = ns["pred_"+key]
            prediction("regression_predictions",data)
    if i == 4:
        table("cluster_centers",pd.DataFrame(ns["kmeans_final"].cluster_centers_,
              columns=ns["cluster_features"]).rename_axis("Cluster").reset_index())
        table("cluster_profiles",ns["profile_raw"].reset_index())
        table("cluster_z",ns["cluster_z_means"].reset_index())
        table("cluster_selection",pd.DataFrame(dict(k=ns["k_range"],inertia=ns["inertias"],
                                                       silhouette=ns["sil_scores"])))
        table("pca_variance",pd.DataFrame(dict(component=["PC1","PC2"],ratio=ns["var_ratio"])))
        coords = ns["X_pca"]
        prediction("cluster_assignments",pd.DataFrame(dict(row_id=ns["df"].index,
            cluster=ns["df"].Cluster, PC1=coords[:,0], PC2=coords[:,1])))
    if i == 5:
        table("subgroup_metrics",ns["summary"].rename_axis("族群").reset_index())
        table("fold_centers",ns["centers_by_fold"].rename_axis("族群").reset_index())
        prediction("rf_oof",ns["oof"].rename_axis("row_id").reset_index())
    if i == 6:
        table("strategy_metrics",ns["table"].rename_axis("策略").reset_index())
        table("strategy_thresholds",pd.DataFrame(ns["audit"],columns=["折","名額","年輕門檻","其他門檻","保留數"]))
        prediction("strategies",ns["out"].rename_axis("row_id").reset_index())
    if i in (7,8):
        table("model_comparison" if i==7 else "feature_ablation",
              ns["summary"].rename_axis("模型").reset_index())
        data = ns["out"].rename_axis("row_id").reset_index()
        for key in ("群","模型"):
            data[key] = data[key].astype("category")
        prediction("classification_oof" if i==7 else "ablation_oof",data)


def run(i):
    path = BOOKS[i-1]
    print("START",path.name)
    os.chdir(path.parent)
    for d in ("tables","predictions","figures"):
        (RESULTS/d).mkdir(parents=True,exist_ok=True)
    nb = json.loads(path.read_text(encoding="utf8"))
    ns = {"__name__":"__main__"}
    count = 0
    figures = 0

    def flush():
        if buf.tell():
            outputs.append(dict(output_type="stream", name="stdout", text=buf.getvalue()))
            buf.seek(0)
            buf.truncate()

    def emit(data):
        flush()
        outputs.append(dict(output_type="display_data",metadata={},data=data))

    def display(obj):
        data={"text/plain":str(obj)}
        if isinstance(obj,pd.DataFrame):
            data.update({"text/html":obj.to_html(),"text/plain":obj.to_string()})
        emit(data)

    def show():
        nonlocal figures
        for number in plt.get_fignums():
            fig = plt.figure(number)
            figures += 1
            file = RESULTS/"figures"/f"{i:02d}_{figures}.png"
            fig.savefig(file,dpi=110,bbox_inches="tight")
            emit({"image/png":base64.b64encode(file.read_bytes()).decode(),"text/plain":str(fig)})
            plt.close(fig)

    IPython.display.display = display
    plt.show = show
    for idx,c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        count += 1
        outputs = []
        with redirect_stdout(io.StringIO()) as buf:
            exec(compile(s,f"{path.name}:{idx}","exec"),ns)
            flush()
        c.update(outputs=outputs,execution_count=count)
    export(i,ns)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf8")
    print("OK",i,count,figures)


if __name__ == "__main__":
    run(int(sys.argv[1]))
