"""Compare screening rules on identical held-out folds and budgets."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
FILES=[ROOT/"data/cdc_diabetes_891.csv",
       ROOT/"results/predictions/classification_oof.parquet",
       ROOT/"results/predictions/ablation_oof.parquet"]
RULES=["隨機選取","年齡分級優先","BMI 優先"]
ENGINEERED="CatBoost＋BMI × 年齡級"
MODELS=["RF","LightGBM","XGBoost","HistGB","CatBoost",ENGINEERED]
DEFAULT_BUDGET=119071
N_FOLDS=5


def expected_curve(d,key):
    # Treat all rows with the same answer as exchangeable at the cutoff.
    g=d.groupby(key).陽性.agg(["sum","size"]).sort_index(ascending=False)
    return np.interp(np.arange(len(d)+1),np.r_[0,g["size"].cumsum()],np.r_[0,g["sum"].cumsum()])


@st.cache_data(show_spinner="整理五折排序與名額…",max_entries=1)
def build_curves(stamps):
    raw=pd.read_csv(FILES[0],usecols=["Age","BMI","Diabetes_binary"])
    curves={}
    columns=["row_id","折","陽性","分數"]
    for j,name in enumerate(MODELS):
        path,model=(FILES[2],"加BMI乘年齡級") if name==ENGINEERED else (FILES[1],name)
        d=pd.read_parquet(path,filters=[("模型","==",model)],columns=columns).set_index("row_id").sort_index()
        if not d.index.equals(raw.index) or not d.陽性.equals(raw.Diabetes_binary.astype(d.陽性.dtype)):
            raise ValueError("資料列與標籤對應不一致")
        if j==0:
            folds=d.折.copy()
            ref=d.join(raw[["Age","BMI"]])
            parts=[g for _,g in ref.groupby("折")]
            if len(parts)!=N_FOLDS or len(set(map(len,parts)))!=1:
                raise ValueError("本研究需要五個等大保留折")
            curves[RULES[0]]=np.stack([np.linspace(0,g.陽性.sum(),len(g)+1) for g in parts])
            for rule,key in zip(RULES[1:],["Age","BMI"]):
                curves[rule]=np.stack([expected_curve(g,key) for g in parts])
        if not d.折.equals(folds):
            raise ValueError("模型折號不一致")
        curves[name]=np.stack([np.r_[0,g.sort_values("分數",ascending=False,kind="stable").陽性.cumsum()]
                               for _,g in d.groupby("折")])
    return curves,len(raw),int(raw.Diabetes_binary.sum())


def fold_limits(limit):
    if isinstance(limit,(bool,np.bool_)) or not isinstance(limit,(int,np.integer)) or limit<1:
        raise ValueError("名額必須為正整數")
    return limit//N_FOLDS+(np.arange(N_FOLDS)<limit%N_FOLDS)


def compare(curves,limit,total):
    quotas=fold_limits(limit)
    if any(quotas.max()>=c.shape[1] for c in curves.values()):
        raise ValueError("名額超過樣本數")
    hits=pd.Series({m:c[np.arange(N_FOLDS),quotas].sum() for m,c in curves.items()})
    return pd.DataFrame({"辨識人數":hits,"漏判人數":total-hits,"召回率":hits/total,"精確率":hits/limit})


@st.cache_data(show_spinner=False,max_entries=1)
def catboost_groups(stamp):
    """Count each group's positives at every possible within-fold cutoff."""
    d=pd.read_parquet(FILES[1],filters=[("模型","==","CatBoost")],
                      columns=["折","分數","row_id","群","陽性"])
    d=d.sort_values(["折","分數","row_id"],ascending=[True,False,True])
    names=sorted(d.群.unique())
    if len(names)!=4 or sorted(d.折.unique())!=list(range(1,N_FOLDS+1)):
        raise ValueError("請檢查折外預測中的群別與折號")
    by_fold=[]
    for _,part in d.groupby("折"):
        flags=np.column_stack([part.群.eq(name) & part.陽性.eq(1) for name in names])
        by_fold.append(np.vstack([np.zeros(4,dtype=np.int32),flags.cumsum(axis=0,dtype=np.int32)]))
    return names,np.stack(by_fold)


def subgroup_results(n,total,hits):
    names,curves=catboost_groups(FILES[1].stat().st_mtime_ns)
    found=curves[np.arange(N_FOLDS),fold_limits(n)].sum(axis=0)
    positives=curves[:,-1].sum(axis=0)
    if found.sum()!=hits or positives.sum()!=total or (positives==0).any():
        raise ValueError("CatBoost 的總計與各族群人數不一致")
    return pd.DataFrame({"陽性數":positives,"辨識數":found,"漏判數":positives-found,
                         "Recall":found/positives},index=names)


def remember_choice(panel,label,options,key,default):
    """Persist values independently of Streamlit's widget lifecycle."""
    saved="saved_"+key
    value=st.session_state.get(saved,default)
    if value not in options:
        value=default if default in options else options[0]
    if st.session_state.get(key) not in options:
        st.session_state[key]=value
    choice=panel.selectbox(label,options,key=key)
    st.session_state[saved]=choice
    return choice


def save_model_choice(key):
    choice=st.session_state[key]
    st.session_state.primary_model=choice
    if choice!=ENGINEERED:
        st.session_state.last_standard_model=choice


def model_choice(panel,label,options,key):
    # The engineered variant is available only in the nine-way comparison.
    saved=st.session_state.get("primary_model","CatBoost")
    if saved not in options:
        saved=st.session_state.get("last_standard_model","CatBoost")
    st.session_state[key]=saved
    return panel.selectbox(label,options,key=key,on_change=save_model_choice,args=(key,))


def reset_budget():
    st.session_state["budget"]=DEFAULT_BUDGET
    st.session_state["saved_budget"]=DEFAULT_BUDGET


def pct(value):
    """Do not round nonzero counts to 0% or incomplete coverage to 100%."""
    if 0<value<.00005 or .99995<=value<1:
        return f"{value:.4%}"
    return f"{value:.2%}"


def budget_control(size):
    """Keep a single operating point across pages, including after widget cleanup."""
    saved=st.session_state.get("saved_budget",DEFAULT_BUDGET)
    st.session_state.setdefault("budget",saved)
    n=st.slider("邀請名額",1,size,key="budget",format="%d",
                help="各折平均分配名額，餘數由前幾折依序取得。名額設定會保留至其他固定名額分析頁。")
    st.session_state["saved_budget"]=n
    return n


def home_comparison(chart,navigate,slate,clay):
    import plotly.graph_objects as go
    curves,size,total=build_curves(tuple(p.stat().st_mtime_ns for p in FILES))
    with st.container(key="budget_home"):
        st.html('<div class="heading">固定名額下的陽性辨識人數</div><div class="study-description">CatBoost 與三種篩選規則 · 五折交叉驗證</div>')
        left,right=st.columns([1.85,1],gap="medium")
        with left:
            n=budget_control(size)
            t=compare(curves,n,total).loc[RULES+["CatBoost"]]
            vals=t.辨識人數
            fig=go.Figure(go.Bar(y=t.index,x=vals,orientation="h",width=.53,
                marker_color=["#b4bdc5","#8799a7",clay,slate],
                customdata=t.召回率.to_list(),
                text=[("約 " if key in RULES else "")+f"{v:,.0f}" for key,v in vals.items()],
                textposition="outside",textfont=dict(size=14,color="#26384b"),cliponaxis=False,
                hovertemplate="%{y}<br>辨識 %{x:,.1f} 人<br>召回率 %{customdata:.2%}<extra></extra>"))
            fig.update_layout(margin=dict(l=0,r=80,b=30,t=2),bargap=.28,
                yaxis=dict(autorange="reversed",fixedrange=True,automargin=True,ticks="outside",
                           ticklen=8,tickcolor="white"),
                xaxis=dict(range=[0,max(1,vals.max())],gridcolor="#e5e8eb",fixedrange=True,
                           tickformat=",.0f",nticks=3,tickangle=0,automargin=True,zeroline=False,tickmode="linear" if vals.max()<4 else "auto",
                           dtick=1 if vals.max()<4 else None))
            chart(fig,"budget_overview",214)
        with right:
            delta=vals["CatBoost"]-vals["BMI 優先"]
            gap=100*delta/total
            message=(f"約{'多' if delta>0 else '少'}辨識 {abs(delta):,.0f} 人"
                     if abs(delta)>=.5 else ("辨識人數相同" if delta==0 else "相差不到 1 人"))
            gap_text=f"{gap:+.2f} 個百分點" if abs(gap)>=.005 else ("相同" if gap==0 else "不足 0.01 個百分點")
            coverage=pct(n/size)
            st.html(f"""<div class="outcome"><span>CatBoost 相較於 BMI 優先</span>
            <strong>{message}</strong><p>邀請 {n:,} 人（{coverage}）<br>
            召回率差異　{gap_text}</p></div>""")
            st.button("完整策略比較",key="open_rules",on_click=navigate,
                      args=(5,"規則與模型比較"),width="stretch")
            st.button("恢復 119,071 個名額",key="home_reset",on_click=reset_budget,
                      disabled=n==DEFAULT_BUDGET,width="stretch")
        st.caption("前三項為期望值。辨識人數依既有問卷標籤計算，不能推估新增確診人數。")
    return n,subgroup_results(n,total,vals["CatBoost"])


def budget_view(draw,numbers,slate,clay):
    import plotly.graph_objects as go
    curves,size,total=build_curves(tuple(p.stat().st_mtime_ns for p in FILES))
    n=budget_control(size)
    a,b=st.columns(2)
    rule=remember_choice(a,"比較基準",RULES,"simple_rule","BMI 優先")
    model=model_choice(b,"機器學習模型",MODELS,"method")
    t=compare(curves,n,total)
    x,y=t.loc[model],t.loc[rule]
    diff=x.辨識人數-y.辨識人數
    shown_diff=f"{diff:+,.0f}" if abs(diff)>=.5 else ("0" if diff==0 else "不足 1 人")
    numbers(問卷覆蓋率=pct(n/size),基準預期辨識=f"{y.辨識人數:,.0f}",
            模型辨識人數=f"{x.辨識人數:,.0f}",辨識人數差=shown_diff)
    gap=(x.召回率-y.召回率)*100
    explanation=(f"約{'多' if diff>0 else '少'}辨識 <b>{abs(diff):,.0f}</b> 人" if abs(diff)>=.5
                 else ("辨識人數相同" if diff==0 else "辨識人數相差不到 1 人"))
    st.html(f'<div class="callout">{model} 相較於{rule}，{explanation}，召回率差 {gap:+.2f} 個百分點。</div>')
    fig=go.Figure(go.Bar(y=t.index,x=t.辨識人數,orientation="h",customdata=t.召回率,
        marker_color=[slate if i==model else clay if i==rule else "#bac4cb" for i in t.index],
        texttemplate="%{x:,.0f}",textposition="outside",cliponaxis=False,
        hovertemplate="%{y}<br>辨識 %{x:,.1f} 人<br>召回率 %{customdata:.2%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed",tickmode="array",tickvals=t.index.tolist(),
                     ticktext=[key.replace("＋","<br>＋") for key in t.index],tickfont_size=12)
    fig.update_layout(margin=dict(r=58,b=48))
    fig.update_xaxes(range=[0,max(1,t.辨識人數.max())],title="辨識人數",
                     tickangle=0,nticks=3,tickformat=",.0f",dtick=1 if n<4 else None)
    draw(f"陽性辨識人數 · {model} 對照{rule}",fig,400)
    st.caption("陶紅為基準，灰藍為選取模型。前三項為期望值，非新增確診人數。")
    with st.expander("計算方式與完整數據"):
        st.write("每折平均分配名額，餘數依折號順序分配。年齡分級與 BMI 由高到低排序，分界同分者按該組陽性比例估計。模型同分沿用原始資料列順序。加上 BMI × 年齡級的版本曾在相同資料上挑選，屬探索性結果。")
        st.dataframe(t.style.format({"辨識人數":"{:,.2f}","漏判人數":"{:,.2f}","召回率":"{:.2%}","精確率":"{:.2%}"}))
        st.download_button("下載本次比較",t.rename_axis("方法").to_csv().encode("utf-8-sig"),f"budget_{n}.csv","text/csv")

