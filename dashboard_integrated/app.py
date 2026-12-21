from pathlib import Path
from urllib.parse import quote
from benchmarks import home_comparison, pct
from analysis_views import VIEWS, table, SLATE, CLAY, GROUPS

import streamlit as st
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="美國 CDC 健康問卷分析", layout="wide", initial_sidebar_state="auto")
st.html(HERE / "style.css")

FONT = "Arial, Microsoft JhengHei, sans-serif"

paths = {
    "overview": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6",
    "tree": "M15 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M10 8l-5 8 M14 8l5 8 M7 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M23 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    "scatter": "M3 3v18h18 M7 16h.6m3-5h.6m3 3h.6m2-8h.6m2 4h.6",
    "people": "M15 7a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M6 21v-2a6 6 0 0 1 12 0v2z M5 6a3 3 0 0 0 0 6 M19 6a3 3 0 0 1 0 6 M5 15q-4 0-4 5 M19 15q4 0 4 5",
    "settings": "M2 5h4m4 0h12M2 12h12m4 0h4M2 19h5m4 0h11 M10 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M18 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M11 19a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "simulate": "M9 3h6M10 3v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M8 14h8",
}


def icon(key):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75">'
            f'<path d="{paths[key]}"/></svg>')


def chart(fig, key, height):
    fig.update_layout(height=height, font=dict(family=FONT, color="#172333", size=14),
                      paper_bgcolor="white", plot_bgcolor="white", showlegend=False,
                      hoverlabel=dict(bgcolor="white", font_size=14), dragmode=False)
    st.plotly_chart(fig, key=key, theme=None, width="stretch",
                    config=dict(displayModeBar=False, responsive=True, scrollZoom=False))


# Route, visible label and SVG key. Order follows VIEWS, after the overview.
PAGES = (
    ("overview", "研究總覽", "overview"),
    ("explore", "健康數據分析", "search"),
    ("classification", "糖尿病辨識", "tree"),
    ("bmi", "BMI 預測分析", "scatter"),
    ("groups", "健康族群畫像", "people"),
    ("strategy", "篩選策略分析", "settings"),
    ("scenario", "健康條件模擬", "simulate"),
)
routes = [item[0] for item in PAGES]


def navigate(i,topic=None):
    if topic:
        st.session_state.study_topic=topic
    st.session_state.page = i
    st.query_params["view"] = routes[i]


slug=st.query_params.get("view","overview")
page = st.session_state.setdefault("page",routes.index(slug) if slug in routes else 0)
rules = []
for i in (0,1,4,2,3,6,5):
    if i in (1,6,2):
        st.sidebar.html('<div class="section-name">'+{1:"數據探索",6:"互動體驗",2:"模型研究"}[i]+'</div>')
    _,label,k=PAGES[i]
    svg = icon(k)
    rules.append(f'.st-key-nav{i} button::before {{mask: url("data:image/svg+xml,{quote(svg)}") center/contain no-repeat}}')
    st.sidebar.button(label,key=f"nav{i}",width="stretch",on_click=navigate,args=(i,),
                      type="primary" if page==i else "secondary")
st.html("<style>"+"".join(rules)+"</style>")
with st.sidebar.expander("研究方法與資料來源"):
    st.markdown("""[UCI 891 健康問卷](https://archive.ics.uci.edu/dataset/891/)

樣本統計未加權。比對原作者的三分類檔後，二分類陽性僅對應糖尿病類別，4,631 筆前期歸在陰性組。不能推估未來發病率。

**分類**　五折交叉驗證，每筆問卷僅在所屬保留折評估一次。

**BMI 迴歸**　保留 20% 樣本作為測試集。

**分群**　K-Means 使用 11 項特徵，不含糖尿病標籤。""")
# A fresh checkout includes aggregate tables but no survey, row-level scores or model.
root=HERE.parent
required={
    "overview":["data/cdc_diabetes_891.csv","results/predictions/classification_oof.parquet",
                "results/predictions/ablation_oof.parquet"],
    "explore":["data/cdc_diabetes_891.csv"],
    "classification":["results/predictions/classification_oof.parquet"],
    "bmi":["results/predictions/regression_predictions.parquet"],
    "groups":["results/predictions/cluster_assignments.parquet"],
    "strategy":["data/cdc_diabetes_891.csv","results/predictions/classification_oof.parquet",
                "results/predictions/ablation_oof.parquet","results/predictions/strategies.parquet"],
    "scenario":["results/models/catboost_fold1.cbm","results/models/scenario.json"],
}
tables={
    "overview":"dataset_summary labels model_comparison",
    "explore":"",
    "classification":"model_comparison dataset_summary feature_importance",
    "bmi":"regression_metrics coefficients",
    "groups":"cluster_profiles cluster_z pca_variance cluster_selection",
    "strategy":"strategy_metrics model_comparison feature_ablation",
    "scenario":"cluster_profiles",
}
route=routes[page]
inputs=required[route]+[f"results/tables/{name}.csv" for name in tables[route].split()]
missing=[f for f in inputs if not (root/f).is_file()]
if missing:
    st.title("本機研究資料尚未備妥")
    st.info("此頁需要原始問卷或本機重建的研究檔。請在專案根目錄依序執行以下指令，完成後重新載入。")
    st.code("\n".join(r".\.venv\Scripts\python.exe -X utf8 scripts/" + name + ".py"
                      for name in ("prepare_data","run_phase2","build_scenario","verify_release")),language="powershell")
    st.caption("完整重建會更新本機 Notebook 輸出和研究結果。若只缺情境模型且其他步驟已完成，可直接執行 build_scenario.py。")
    st.write("此頁缺少的檔案")
    st.code("\n".join(missing),language="text")
    st.stop()
if page:
    VIEWS[page-1]()
    st.stop()
stats = table("dataset_summary").數量
counts = table("labels").人數
comp = table("model_comparison")
assert counts.sum() == stats["問卷筆數"] and comp.名額.nunique()==1

st.html('<div class="intro"><h1>美國 CDC 健康問卷分析</h1>糖尿病辨識與篩選策略比較</div>')
st.html(f"""<div class="measures">
<div class="panel"><small>受訪人數</small><strong>{counts.sum():,}</strong></div>
<div class="panel"><small>陽性人數</small><strong>{counts[1]:,}</strong></div>
<div class="panel"><small>樣本陽性比例</small><strong>{counts[1]/counts.sum():.2%}</strong></div>
<div class="panel"><small>分類模型</small><strong>{len(comp)}</strong></div></div>""")
budget,groups=home_comparison(chart,navigate,SLATE,CLAY)
hits=int(groups.辨識數.sum())
missed=int(groups.漏判數.sum())
avg=hits/counts[1]
st.html(f"""<div class="study-title">CatBoost 辨識效能</div>
<div class="study-description">辨識陽性 {hits:,} 人　漏判 {missed:,} 人　
召回率（Recall）{pct(avg)}　精確率（Precision）{pct(hits/budget)}</div>""")
left,right = st.columns([2,1],gap="small")
with left.container(key="recall"):
    st.html('<div class="heading">各族群召回率</div><div class="note">各折獨立分群，虛線代表整體召回率</div>')
    names = GROUPS
    fig = go.Figure(go.Bar(x=groups.Recall,y=names,orientation="h",width=.46,
        marker_color=[CLAY if x==groups.Recall.min() and x<avg else SLATE for x in groups.Recall],
        customdata=groups[["陽性數","漏判數"]].values,hovertext=[pct(v) for v in groups.Recall],
        hovertemplate="%{y}<br>召回率 %{hovertext}<br>陽性 %{customdata[0]:,} 人<br>漏判 %{customdata[1]:,} 人<extra></extra>"))
    fig.update_layout(margin=dict(l=1,r=75,t=38,b=32),
        yaxis=dict(autorange="reversed",ticks="outside",tickcolor="white",ticklen=9,automargin=True,fixedrange=True),
        xaxis=dict(range=[0,1],tickformat=".0%",dtick=.5,tickangle=0,gridcolor="#dae3eb",fixedrange=True,zeroline=False))
    for label,rate in zip(names,groups.Recall):
        fig.add_annotation(x=1,xref="paper",y=label,xanchor="left",xshift=6,
                           text=f"<b>{pct(rate)}</b>",showarrow=False)
    fig.add_vline(x=avg,line_dash="dash",line_color="#546678",line_width=1.5)
    fig.add_annotation(x=avg,y=1,yref="paper",yanchor="bottom",yshift=4,showarrow=False,
                       xanchor="right" if avg>.65 else "left" if avg<.35 else "center",
                       text=f"整體 {pct(avg)}",bgcolor="#edf1f4",font_color="#334f65",borderpad=3)
    chart(fig,"group_recall",245)

with right.container(key="labels"):
    minimum=groups.Recall.min()
    lowest=[name for name,rate in zip(names,groups.Recall) if rate==minimum]
    title="四群召回率相同" if len(lowest)==4 else "召回率最低" if len(lowest)==1 else "召回率並列最低"
    label="全部族群" if len(lowest)==4 else "、".join(lowest)
    if missed==0:
        note="所有問卷陽性個案均已入選。"
    elif len(lowest)==4:
        note=f"全體漏判 {missed:,} 人。"
    else:
        n_low=groups.loc[groups.Recall.eq(minimum),"漏判數"].sum()
        gap=(avg-minimum)*100
        gap_text=f"{gap:.2f}" if gap>=.005 else "不到 0.01"
        note=f"低於整體 {gap_text} 個百分點。漏判 {n_low:,} 人，占全部漏判的 {n_low/missed:.2%}。"
    st.html(f"""<div class="finding"><div class="heading">{title}</div>
    <span>{label}</span><strong>{pct(minimum)}</strong><p>{note}</p></div>""")
    st.button("隨機森林策略分析",key="open_fixed",on_click=navigate,args=(5,"篩選策略"),width="stretch")

with st.container(key="launch"):
    for col,(idx,title) in zip(st.columns(3),[(1,"探索健康資料"),(2,"比較分類模型"),(6,"模擬健康條件")]):
        col.button(title+"　→",key=f"jump{idx}",on_click=navigate,args=(idx,),width="stretch")
with st.expander("指標定義與排序方法"):
    st.markdown("""**問卷陽性**　依檔案逐列核對，前期歸入 0 類。陽性比例不含糖尿病前期。

**召回率（Recall）**　實際陽性者中，入選者所占的比例。

**精確率（Precision）**　入選者中，實際陽性者所占的比例。

**族群召回率**＝該群成功辨識的陽性人數 ÷ 該群實際陽性人數。每折依訓練資料分群，較年輕活躍群是相對特徵描述。

**固定名額比較**　各折按分數排序。年齡與 BMI 同分時以該組陽性比例估算，模型同分以原資料順序決定。預設名額源自隨機森林門檻 0.40 的標記人數。""")
