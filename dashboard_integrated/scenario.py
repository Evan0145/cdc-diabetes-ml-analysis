"""Questionnaire encoding and local scenario inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

MODEL_DIR = Path(__file__).resolve().parents[1] / "results/models"
LABELS = {
    "BMI":"BMI", "Age":"年齡", "Sex":"性別", "GenHlth":"自評健康",
    "HighBP":"高血壓", "HighChol":"高膽固醇", "PhysActivity":"近 30 天工作以外的運動",
    "Smoker":"吸菸史（累計至少 100 支）", "DiffWalk":"行走或爬樓梯困難",
    "CholCheck":"近五年檢查膽固醇", "Stroke":"中風病史",
    "HeartDiseaseorAttack":"冠心病或心肌梗塞病史", "Fruits":"每天至少一次水果",
    "Veggies":"每天至少一次蔬菜", "HvyAlcoholConsump":"重度飲酒",
    "AnyHealthcare":"有醫療保障", "NoDocbcCost":"近一年因費用無法就醫",
    "MentHlth":"近 30 天心理不適天數", "PhysHlth":"近 30 天身體不適天數",
    "Education":"教育分級", "Income":"收入分級",
}
AGE = ["18–24"] + [f"{a}–{a+4}" for a in range(25,80,5)] + ["80 以上"]
CATEGORIES = {
    "Age":dict(enumerate(AGE,1)), "Sex":{0:"女性",1:"男性"},
    "GenHlth":dict(enumerate(["極佳","非常好","良好","尚可","極差"],1)),
    "Education":dict(enumerate(["未上學或幼兒園","小學至八年級","高中未畢業","高中畢業",
                                "部分大專教育","大學畢業以上"],1)),
    "Income":dict(enumerate(["低於 10,000","10,000–14,999","15,000–19,999","20,000–24,999",
                             "25,000–34,999","35,000–49,999","50,000–74,999","75,000 以上"],1)),
}
BOUNDS={"BMI":(12,98),"MentHlth":(0,30),"PhysHlth":(0,30)}
for col in LABELS:
    if col not in BOUNDS and col not in CATEGORIES:
        CATEGORIES[col]={0:"否",1:"是"}

BASE = dict(BMI=32,Age=6,Sex=1,GenHlth=3,HighBP=1,HighChol=0,PhysActivity=0,
            Smoker=0,DiffWalk=0,CholCheck=1,Stroke=0,HeartDiseaseorAttack=0,Fruits=1,
            Veggies=1,HvyAlcoholConsump=0,AnyHealthcare=1,NoDocbcCost=0,MentHlth=0,
            PhysHlth=0,Education=5,Income=6)
PRESETS={
    "中年少運動": BASE,
    "年輕活躍": dict(BASE,Age=3,BMI=23,GenHlth=1,HighBP=0,PhysActivity=1),
    "高齡慢性疾病": dict(BASE,Age=11,BMI=29,HighChol=1,GenHlth=4,PhysHlth=8),
    "行動受限": dict(BASE,Age=9,BMI=34,GenHlth=4,DiffWalk=1,PhysHlth=20,MentHlth=8),
    "自訂（從一般示例開始）": dict(BASE,Age=7,BMI=27,HighBP=0,GenHlth=2,PhysActivity=1),
}


def feature_stats(d, col):
    # Group numeric ranges before calculating proportions, keeping every row.
    key=d[col]
    if col=="BMI":
        key=pd.cut(key,[-np.inf,18.5,25,30,35,40,np.inf],right=False,
                   labels=["<18.5","18.5–<25","25–<30","30–<35","35–<40","≥40"])
    elif col in BOUNDS:
        key=pd.cut(key,[-1,0,5,10,15,20,25,30],
                   labels=["0","1–5","6–10","11–15","16–20","21–25","26–30"])
    t=d.groupby(key,observed=True).Diabetes_binary.agg(樣本數="size",陽性數="sum")
    t["陽性比例"]=t.陽性數/t.樣本數
    if col in CATEGORIES:
        t.index=t.index.map(CATEGORIES[col])
    return t.rename_axis(LABELS[col])


def read_model():
    meta=json.loads((MODEL_DIR/"scenario.json").read_text(encoding="utf8"))
    model=CatBoostClassifier().load_model(str(MODEL_DIR/"catboost_fold1.cbm"))
    if model.feature_names_!=meta["features"] or set(meta["features"])!=set(LABELS):
        raise ValueError("模型與問卷欄位不同，請重新核對研究 03。")
    return model,meta


def infer(model,meta,x):
    if not x.columns.is_unique or set(x.columns)!=set(LABELS):
        raise ValueError("情境須包含全部 21 個特徵")
    for col,choices in CATEGORIES.items():
        if not x[col].isin(choices.keys()).all():
            raise ValueError(LABELS[col])
    for col,(lo,hi) in BOUNDS.items():
        if not (x[col].between(lo,hi) & x[col].mod(1).eq(0)).all():
            raise ValueError(LABELS[col])
    scores=model.predict_proba(x[meta["features"]],thread_count=4)[:,1]
    z=(x[meta["cluster_features"]].to_numpy()-meta["mean"])/meta["scale"]
    distances=np.column_stack([((z-center)**2).sum(axis=1) for center in meta["centers"]])
    return scores,distances.argmin(axis=1)
