"""Check the displayed cumulative curves with direct cutoff calculations."""
from benchmarks import FILES,MODELS,RULES,build_curves,compare
import numpy as np
import pandas as pd

curves,size,total=build_curves(tuple(p.stat().st_mtime_ns for p in FILES))
budgets=[1,4,5,25000,100000,119071,size-1,size]
raw=pd.read_csv(FILES[0])
oof=pd.read_parquet(FILES[1])
folds=oof[oof.模型=="CatBoost"].set_index("row_id").折
raw["fold"]=folds
assert not raw.fold.isna().any()
for k in budgets:
    ref=np.zeros(3)
    for f,d in raw.groupby("fold"):
        count=k//5+int(f<=k%5)
        if count==0:
            continue
        ref[0]+=count*d.Diabetes_binary.mean()
        for j,col in enumerate(["Age","BMI"],1):
            cutoff=d[col].nlargest(count).min()
            above=d[col]>cutoff
            ref[j]+=d.loc[above,"Diabetes_binary"].sum()+(count-above.sum())*d.loc[d[col]==cutoff,"Diabetes_binary"].mean()
    t=compare(curves,k,total)
    np.testing.assert_allclose(t.loc[RULES,"辨識人數"],ref)
    assert t.辨識人數.between(0,min(total,k)).all()
    assert t.精確率.between(0,1).all()
for m,c in curves.items():
    assert (np.diff(c,axis=1)>=-1e-10).all()
t=compare(curves,119071,total)
np.testing.assert_array_equal(t.loc[MODELS,"辨識人數"],[31168,31333,31319,31318,31346,31388])
print("PASS 8 budgets, rule expectations, all 6 model totals and monotonicity")

