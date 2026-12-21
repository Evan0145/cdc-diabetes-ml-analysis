from pathlib import Path
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

app=AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=35).run()

def check(*texts):
    assert not app.exception,app.exception
    html=" ".join(i.proto.body for i in app.get("html"))
    for t in texts:
        assert t in html,t

def click(k):
    app.button(key=k).click().run()
    check()

def bmi(n):
    app.number_input(key="answer_BMI").set_value(n).run()
    check()

oof=pd.read_parquet(Path(__file__).resolve().parents[1]/"results/predictions/classification_oof.parquet",
                    filters=[("模型","==","CatBoost")]).sort_values("row_id")
def check_home(n):
    def pct(v):
        return f"{v:.4%}" if v not in (0,1) and f"{v:.2%}" in ("0.00%","100.00%") else f"{v:.2%}"
    # Independently rank within each fold; do not use the app's cumulative curves.
    selected=oof.groupby("折").分數.rank(method="first",ascending=False)<=n//5+(oof.折<=n%5).astype(int)
    assert selected.sum()==n
    subset=oof.loc[oof.陽性.eq(1),["群"]].assign(selected=selected)
    rates=subset.groupby("群",observed=True).selected.mean().sort_index()
    hits=int(subset.selected.sum())
    check(f"{n:,} 人",f"辨識陽性 {hits:,} 人",f"漏判 {len(subset)-hits:,} 人",
          pct(hits/n),pct(hits/len(subset)),pct(rates.min()))
    bar,groups=[json.loads(el.proto.spec) for el in app.get("plotly_chart")]
    assert bar["data"][0]["text"][-1]==f"{hits:,}"
    assert [a["text"] for a in groups["layout"]["annotations"][:4]]==[
        f"<b>{pct(x)}</b>" for x in rates]
    assert np.isclose(groups["layout"]["shapes"][0]["x0"],hits/len(subset))
    if rates.nunique()==1:
        check("四群召回率相同")
    elif (rates==rates.min()).sum()>1:
        check("並列最低")
    print("PASS home",n,hits,rates.round(4).tolist())

check("30.75%","6,339","119,071","88.68%","26.33%")
check("固定名額下的陽性辨識人數","樣本陽性比例","召回率（Recall）","精確率（Precision）")
check_home(119071)
for n in (1,4,5,25368,50736,253679,253680):
    app.slider(key="budget").set_value(n).run()
    check_home(n)
app.slider(key="budget").set_value(100000).run()
check_home(100000)
click("open_rules")
assert app.slider(key="budget").value==100000
click("nav2")
assert app.dataframe[0].value["標記"].tolist()==[100000,100000]
click("nav0")
app.slider(key="budget").set_value(253680).run()
check("辨識人數相同")
click("home_reset")
check("6,339")
click("jump6")
check("0.5190","變更 0 項")
assert any("不能推算個人患病機率" in x.value for x in app.caption)
bmi(29)
check("0.4469","-0.0721","變更 1 項")
click("save")
check("+0.0000","變更 0 項")
bmi(24)
click("restore")
assert app.session_state["sim_current"]["BMI"]==29
click("nav0")
click("jump1")
assert any("陽性不含糖尿病前期" in it.proto.body for it in app.get("html"))
app.selectbox[0].select("女性").run()
check("141,974")
click("nav0")
click("jump2")
check("178")
headers=json.loads(app.dataframe[0].proto.columns)
for key in ("召回率","精確率","AUC","找出","漏判","誤報"):
    assert headers[key]["help"]
assert headers["AUC"]["label"]=="ROC-AUC"
click("nav3")
check("13.15","MAE｜平均絕對誤差","RMSE｜均方根誤差","R²｜決定係數")
assert any(e.label=="迴歸指標定義" for e in app.expander)
app.selectbox(key="bmi_model").select("未限深決策樹").run()
check("-0.5913")
click("nav4")
check("77,228")
app.toggle(key="compare_groups").set_value(True).run()
check()
profiles=pd.read_csv(Path(__file__).resolve().parents[1]/"results/tables/cluster_profiles.csv")
for left in range(4):
    app.radio[0].set_value(app.radio[0].options[left]).run()
    for right in range(4):
        if left==right:
            continue
        app.selectbox(key=f"contrast_{left}").select(right).run()
        check()
        frame=app.dataframe[0].value
        assert len(frame)==13
        assert frame.差值.iloc[0]==profiles.人數.iloc[right]-profiles.人數.iloc[left]
        np.testing.assert_allclose(frame.差值,frame.iloc[:,2]-frame.iloc[:,1],atol=.011)
print("PASS 12 ordered subgroup comparisons")
click("nav0")
click("open_rules")
check("25,007","31,346","+6,339")
app.slider(key="budget").set_value(253680).run()
check("35,346","100.00%")
app.slider(key="budget").set_value(1).run()
check("不到 1 人")
app.slider(key="budget").set_value(119071).run()
app.selectbox(key="simple_rule").select("年齡分級優先").run()
check("23,485")
app.selectbox(key="simple_rule").select("隨機選取").run()
check("16,591")
app.selectbox(key="method").select("XGBoost").run()
click("nav0")
check_home(119071)
click("open_rules")
assert app.selectbox(key="method").value=="XGBoost"
assert app.selectbox(key="simple_rule").value=="隨機選取"
click("nav2")
assert app.selectbox(key="classification_model").value=="XGBoost"
app.selectbox(key="reference_model").select("LightGBM").run()
app.radio(key="class_mode").set_value("分數門檻").run()
app.slider(key="score_threshold").set_value(.6).run()
click("nav5")
app.radio(key="study_topic").set_value("模型與族群").run()
assert app.selectbox(key="group_model").value=="XGBoost"
app.selectbox(key="group_model").select("RF").run()
click("nav2")
assert app.selectbox(key="classification_model").value=="RF"
assert app.selectbox(key="reference_model").value=="LightGBM"
assert app.slider(key="score_threshold").value==.6
for threshold,expected in [(1.,0),(0.,len(oof)),(.6,None)]:
    app.slider(key="score_threshold").set_value(threshold).run()
    check()
    if expected is not None:
        assert app.dataframe[0].value.標記.eq(expected).all()
click("nav0")
click("open_rules")
assert app.slider(key="budget").value==119071
app.selectbox(key="method").select("CatBoost＋BMI × 年齡級").run()
check("31,388")
click("nav2")
assert app.selectbox(key="classification_model").value=="RF"
click("nav5")
assert app.selectbox(key="method").value=="CatBoost＋BMI × 年齡級"
click("nav0")
click("open_fixed")
check("+251","-15")
app.selectbox(key="rf_strategy").select("C").run()
check("119,695")
assert any("+624" in i.value for i in app.info)
app.selectbox(key="rf_strategy").select("A").run()
check("4,172")
click("nav0")
click("nav5")
assert app.selectbox(key="rf_strategy").value=="A"
print("PASS navigation, shared standard model, engineered variant, settings and original strategy")
click("nav6")
check("0.4469","變更 0 項")
click("reset")
check("0.5190")
for preset in app.selectbox(key="sim_choice").options:
    app.selectbox(key="sim_choice").select(preset).run()
    check("變更 0 項")
    app.selectbox(key="answer_Income").select(1).run()
    check("變更 1 項")
    click("reset")
    check("變更 0 項")
print("PASS 7 pages, 3 shortcuts, 5 presets, auto-comparison and baseline")

