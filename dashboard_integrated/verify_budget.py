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

for invalid in (0,-1,1.5,True,size+1):
    with np.testing.assert_raises(ValueError):
        compare(curves,invalid,total)

# Add one seat at a time, in fold order. This independent calculation checks
# all budgets, including fold remainders and tied scores.
from benchmarks import catboost_groups
names,by_group=catboost_groups(FILES[1].stat().st_mtime_ns)
cat=oof[oof.模型=="CatBoost"].sort_values(["折","分數","row_id"],ascending=[True,False,True])
assert cat.groupby("折").size().eq(size//5).all()
for i,name in enumerate(names):
    flags=(cat.群.eq(name) & cat.陽性.eq(1)).to_numpy().reshape(5,-1)
    np.testing.assert_array_equal(by_group[:,1:,i],flags.cumsum(axis=1))
np.testing.assert_array_equal(curves["CatBoost"],by_group.sum(axis=2))
for model in MODELS[:-1]:
    ordered=oof[oof.模型==model].sort_values(["折","分數","row_id"],ascending=[True,False,True])
    expected=ordered.陽性.to_numpy().reshape(5,-1).T.flatten().cumsum()
    limits=np.arange(1,size+1)
    hits=sum(curves[model][i,limits//5+(i<limits%5)] for i in range(5))
    np.testing.assert_array_equal(hits,expected)
print("PASS every integer budget, five standard models and four CatBoost subgroup curves")

