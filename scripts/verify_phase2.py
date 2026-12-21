"""Repeat phase 2 acceptance checks against exported artifacts, without training."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
raw = pd.read_csv(ROOT / "data/cdc_diabetes_891.csv")
y = raw.Diabetes_binary
assert len(raw) == 253680 and y.sum() == 35346 and not raw.isna().any().any()
assert not sys.flags.optimize, "Assertions must be enabled"


def close(a,b):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),atol=1e-10,rtol=1e-10)


def table(name):
    return pd.read_csv(R / "tables" / (name + ".csv"),encoding="utf-8-sig")


def data(name):
    return pd.read_parquet(R / "predictions" / (name + ".parquet")).set_index("row_id")


def auc(actual, scores):
    # Mann–Whitney form, average ranks handle ties
    n = int(actual.sum())
    return (scores.rank()[actual.eq(1)].sum() - n*(n+1)/2)/(n*(len(actual)-n))


def rates(actual, pred):
    tp = int((actual.eq(1) & pred).sum())
    return [(actual==pred).mean(),tp/pred.sum(),tp/actual.sum(),2*tp/(pred.sum()+actual.sum())]


def basics():
    close(table("dataset_summary").iloc[:,1],[len(raw),21,0,raw.drop(columns="ID").duplicated().sum()])
    close(table("labels").iloc[:,1],y.value_counts().sort_index())
    h = data("classification_holdout")
    close(h.index,train_test_split(raw.index,test_size=.2,random_state=42)[1])
    close(h.actual,y.loc[h.index])
    for i,key in enumerate(["base","lr","rf"]):
        p = h[key+"_pred"].astype(bool)
        assert (p == (h[key] > .5)).all()
        close(table("classification_metrics").iloc[i,1:],rates(h.actual,p)+[auc(h.actual,h[key])])
    for th,n,pr,re,f in table("threshold_analysis").values:
        p = h.rf >= th
        close([n,pr,re,f],[p.sum()]+rates(h.actual,p)[1:])
    close(table("feature_importance").importance.sum(),1)
    assert table("feature_importance").nlargest(3,"importance").feature.tolist()==["HighBP","GenHlth","BMI"]
    reg = data("regression_predictions")
    ix = raw.index[raw.BMI.between(15,60)]
    close(reg.index,train_test_split(ix,test_size=.2,random_state=42)[1])
    close(reg.actual,raw.BMI.loc[reg.index])
    for i,key in enumerate(["lr","dt_of","dt_pr","rf"]):
        e = reg.actual-reg[key]
        close(table("regression_metrics").iloc[i,2:],
              [1-(e**2).sum()/((reg.actual-reg.actual.mean())**2).sum(),e.abs().mean(),np.sqrt((e**2).mean())])
    for i,(_,d) in enumerate(reg.groupby(pd.cut(reg.actual,[0,18.5,25,30,35,40,100],right=False),observed=True)):
        e = d.actual-d.rf
        close(table("regression_errors").iloc[i,1:],[len(d),d.actual.mean(),d.rf.mean(),e.mean(),e.abs().mean()])
    c = data("cluster_assignments")
    assert c.index.equals(raw.index) and set(c.cluster)==set(range(4))
    t = table("cluster_profiles").set_index("Cluster")
    cols = t.columns[:-2]
    close(t[cols],raw[cols].groupby(c.cluster).mean())
    close(t.iloc[:,-2],100*y.groupby(c.cluster).mean())
    close(t.iloc[:,-1],c.cluster.value_counts().sort_index())
    close(t.iloc[:,-1],[77228,99411,43168,33873])
    z = (raw[cols]-raw[cols].mean())/raw[cols].std(ddof=0)
    close(table("cluster_z").iloc[:,1:],z.groupby(c.cluster).mean())
    close(table("pca_variance").ratio,c[["PC1","PC2"]].var(ddof=0)/len(cols))
    # KMeans can stop at its tolerance before final assigned means equal fitted centers.
    centers = table("cluster_centers").set_index("Cluster").loc[range(4),cols]
    dist2 = np.column_stack([((z.to_numpy()-center)**2).sum(axis=1) for center in centers.to_numpy()])
    assigned = dist2[np.arange(len(c)),c.cluster.to_numpy()]
    close(assigned,dist2.min(axis=1))
    inertia = assigned.sum()
    ks = table("cluster_selection").set_index("k")
    close(ks.loc[4,"inertia"],inertia)
    close(ks.silhouette.round(4),[.2852,.1585,.1597,.1443,.1489,.1369,.1503])
    print("PASS EDA, holdouts, BMI row mapping, clusters and PCA")


folds = pd.Series(0,index=raw.index)
for i,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(raw,y),1):
    assert not np.intersect1d(tr,te).size
    folds.iloc[te] = i


def oof_check(d):
    assert d.index.is_unique and d.index.sort_values().equals(raw.index)
    assert d.分數.between(0,1).all()
    close(d.陽性,y.loc[d.index])
    close(d.折,folds.loc[d.index])


def check_overlap():
    x=raw.drop(columns=["ID","Diabetes_binary"])
    key=x.groupby(list(x.columns)).ngroup()
    shared=folds.groupby(key).transform("nunique").gt(1)
    assert key.nunique()==227908 and shared.sum()==34504
    print("PASS predictors: 227908 unique profiles; 34504 rows share predictors across folds")


def count(d, p):
    hit = p & d.陽性.eq(1)
    young = d.群.str.startswith("1 ")
    n = hit[young].sum()
    return [p.sum(),hit.sum(),d.陽性.sum()-hit.sum(),hit.sum()/d.陽性.sum(),hit.sum()/p.sum(),
            n,hit.sum()-n,n/d.陽性[young].sum()]


def advanced():
    rf = data("rf_oof")
    s = data("strategies")
    for d in (rf,s):
        oof_check(d)
    close(rf.分數,s.分數)
    assert rf.族群.equals(s.群)
    close(s.A,s.分數>=.4)
    for name,row in table("subgroup_metrics").set_index("族群").iterrows():
        d = s if name=="整體" else s[s.群==name]
        fn = d.陽性[~d.A].sum()
        acc,pr,re,f = rates(d.陽性,d.A)
        close(row,[len(d),d.陽性.sum(),d.A.sum(),fn,fn/d.陽性.sum(),re,pr,f,acc,auc(d.陽性,d.分數)])
    for key,row in table("strategy_metrics").set_index("策略").iterrows():
        close(row,count(s,s[key]))
        if key[0] in "BD":
            close(s.groupby("折")[key].sum(),[23815]+[23814]*4)
    for i,q,young,other,reserve in table("strategy_thresholds").values:
        d = s[s.折==i]
        mask = d.群.str.startswith("1 ")
        close(d.C,d.分數>=np.where(mask,young,other))
        assert d.D50[mask].sum() >= reserve
    close([s.陽性[~s.A].sum(),s.陽性[~s.B].sum(),s.陽性[~s.D50].sum()],[4172,4178,4441])
    close(table("strategy_metrics").set_index("策略").loc[["A","B","C","D35","D40","D45","D50"],"漏判"],
          [4172,4178,4359,4193,4240,4306,4441])
    for name,file,n in [("model_comparison","classification_oof",5),("feature_ablation","ablation_oof",13)]:
        full = data(file)
        t = table(name).set_index("模型")
        assert len(t)==n and set(full.模型)==set(t.index) and len(full)==len(raw)*n
        for model,d in full.groupby("模型",observed=True):
            d = d.sort_index()
            oof_check(d)
            assert (d.群.astype(str)==s.群).all()
            ranks = d.groupby("折").分數.rank(method="first",ascending=False)
            close(d.入選,ranks<=23814+d.折.eq(1).astype(int))
            vals = count(d,d.入選)
            close(t.loc[model].iloc[:8],vals[:5]+[auc(d.陽性,d.分數),vals[5],vals[7]])
            if model=="RF":
                close(d.分數,rf.分數)
                close(d.入選,s.B)
            if model=="CatBoost":
                cat = d.分數.copy()
            if model=="原始21欄":
                close(cat,d.分數)
        if n==5:
            close(t.loc[["RF","LightGBM","XGBoost","CatBoost","HistGB"],"漏判"],[4178,4013,4027,4000,4028])
        else:
            close(t.少漏判,4000-t.漏判)
            close(t.AUC差,t.AUC-t.loc["原始21欄","AUC"])
            close(t.loc["加BMI乘年齡級","漏判"],3958)
            close(t.loc[["加健康指標","全部新增","加生活指標","移除HighChol","移除HighBP","只用五欄",
                         "移除Age","移除BMI","移除GenHlth","只用三欄","只用BMI"],"漏判"],
                  [3987,3987,4011,4177,4322,4377,4473,4582,4715,6098,10347])
        print("PASS",file,len(full))
        del full
    print("PASS subgroup, nested strategies, OOF alignment, cross-study predictions")


def artifacts():
    files = sorted(p for p in (ROOT/"notebooks").rglob("*.ipynb")
                   if ".ipynb_checkpoints" not in p.parts)
    assert len(files)==8
    count = 0
    for i,file in enumerate(files,1):
        nb = json.loads(file.read_text(encoding="utf8"))
        cells = [c for c in nb["cells"] if c["cell_type"]=="code"]
        assert [c["execution_count"] for c in cells]==list(range(1,len(cells)+1))
        j = 0
        for cell in cells:
            count += 1
            for output in cell["outputs"]:
                assert output["output_type"]!="error"
                if "image/png" in output.get("data",{}):
                    j += 1
                    path = R/"figures"/f"{i:02d}_{j}.png"
                    assert path.read_bytes()==base64.b64decode(output["data"]["image/png"])
                    with Image.open(path) as img:
                        img.verify()
        assert j==[2,3,2,3,0,0,0,0][i-1]
    assert count==45
    for file in (R/"tables").glob("*.csv"):
        assert len(pd.read_csv(file))>0
    print("PASS 8 notebooks, 45 cells, 10 figures")


if __name__=="__main__":
    basics()
    check_overlap()
    advanced()
    artifacts()
