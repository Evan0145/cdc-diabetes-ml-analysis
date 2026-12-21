"""Interactive views over local, precomputed phase-two results."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve
from benchmarks import budget_view, budget_control, fold_limits, model_choice, remember_choice
from scenario import (LABELS, CATEGORIES, BOUNDS, PRESETS, MODEL_DIR, feature_stats,
                      read_model, infer)

ROOT = Path(__file__).resolve().parents[1]
SLATE, SAGE, CLAY, PLUM = "#3b5973", "#526d61", "#ad422b", "#825974"
COLORS = [SLATE, CLAY, SAGE, PLUM]
GROUPS = ["活躍高血壓群", "較年輕活躍群", "少運動群", "行動受限群"]
GROUP_TICKS = ["活躍<br>高血壓群","較年輕<br>活躍群","少運動群","行動<br>受限群"]
SHORT_LABELS = dict(LABELS, Age="年齡", GenHlth="自評健康", PhysActivity="有運動",
                    Smoker="吸菸史", DiffWalk="行走困難", CholCheck="膽固醇檢查",
                    HeartDiseaseorAttack="心臟病史", Stroke="中風史", Fruits="每日水果",
                    Veggies="每日蔬菜", AnyHealthcare="醫療保障", NoDocbcCost="費用阻礙就醫",
                    MentHlth="心理不適天數", PhysHlth="身體不適天數", Diabetes_binary="糖尿病標籤")
FEATURES = ["BMI","自評健康","身體不適","心理不適","年齡級","收入級","高血壓","高膽固醇","有運動","行走困難","吸菸史"]


def table(name):
    return pd.read_csv(ROOT / "results/tables" / f"{name}.csv", index_col=0)


@st.cache_data(max_entries=12, show_spinner=False)
def cached(path, stamp, model):
    if path.suffix == ".csv":
        return pd.read_csv(path).drop(columns="ID")
    return pd.read_parquet(path, filters=[("模型", "==", model)] if model else None)


def load(name=None, model=None):
    path = ROOT / ("data/cdc_diabetes_891.csv" if name is None else f"results/predictions/{name}.parquet")
    return cached(path, path.stat().st_mtime_ns, model)


def intro(title, line):
    st.html(f'<div class="intro"><h1>{title}</h1>{line}</div>')


def numbers(**values):
    labels={"決定係數":"R²｜決定係數","MAE":"MAE｜平均絕對誤差","RMSE":"RMSE｜均方根誤差",
            "平均BMI":"平均 BMI","成功辨識":"真陽性人數"}
    st.html('<div class="measures">' + ''.join(
        f'<div class="panel"><small>{labels.get(k,k)}</small><strong>{v}</strong></div>'
        for k,v in values.items()) + '</div>')


def draw(title, fig, height=305, legend=False):
    fig.update_layout(template="plotly_white", height=height,
        font=dict(family="Arial, Microsoft JhengHei, sans-serif",size=13,color="#293951"),
        showlegend=legend,legend=dict(orientation="h",x=.5,xanchor="center",y=-.2),hoverlabel=dict(bgcolor="white"),
        colorway=COLORS, paper_bgcolor="white", plot_bgcolor="white")
    if fig.data[0].type != "scatterpolar":
        margin=dict(l=10,r=15,t=12,b=12)
        margin.update(fig.layout.margin.to_plotly_json())
        fig.update_layout(margin=margin)
    else:
        # Place the radial scale between spokes, away from the right-hand category.
        fig.update_polars(radialaxis=dict(angle=36,tickvals=[.5,1],tickfont_size=11),
                          angularaxis=dict(tickfont_size=12))
    fig.update_xaxes(automargin=True, gridcolor="#eef2f6")
    fig.update_yaxes(automargin=True, gridcolor="#eef2f6")
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.plotly_chart(fig,theme=None,width="stretch",config={"displaylogo":False,"displayModeBar":False})


def bars(s, pct=False, signed=False, color=SLATE, integer=False):
    colors = [CLAY if signed and v<0 else color for v in s]
    names=s.index.astype(str).tolist()
    labels=[SHORT_LABELS.get(k,k) for k in names]
    fmt=".2%" if pct else ",.0f" if integer else ",.2f"
    fig = go.Figure(go.Bar(x=s,y=names,orientation="h",marker_color=colors))
    fig.update_yaxes(type="category",autorange="reversed",tickvals=names,ticktext=labels,
                     ticks="outside",ticklen=5,tickcolor="white",tickfont_size=12)
    fig.update_layout(margin=dict(r=64))
    fig.update_xaxes(nticks=4)
    if integer:
        fig.update_xaxes(tickformat="~s",tickangle=0,nticks=3)
    for name,val in s.items():
        fig.add_annotation(xref="paper",x=1,xanchor="left",xshift=5,y=str(name),
                           showarrow=False,text=format(val,fmt),font_size=12)
    if pct:
        fig.update_xaxes(tickformat=".0%")
    return fig


def explore():
    intro("健康數據分析","未加權問卷樣本 · 陽性不含糖尿病前期")
    raw = load()
    a,b,c = st.columns(3)
    sex = a.selectbox("性別",["全部","女性","男性"])
    age = b.slider("年齡分級",1,13,(1,13),help="1 為 18–24 歲，2 至 12 每級五歲，13 為 80 歲以上。")
    bmi = c.slider("BMI 範圍",int(raw.BMI.min()),int(raw.BMI.max()),(int(raw.BMI.min()),int(raw.BMI.max())))
    d = raw[raw.Age.between(*age) & raw.BMI.between(*bmi)]
    if sex!="全部":
        d = d[d.Sex.eq(int(sex=="男性"))]
    if d.empty:
        st.info("無符合條件的樣本，請調整篩選範圍。")
        return
    numbers(樣本數=f"{len(d):,}",平均BMI=f"{d.BMI.mean():.2f}",陽性比例=f"{d.Diabetes_binary.mean():.2%}",
            全樣本陽性比例=f"{raw.Diabetes_binary.mean():.2%}")
    gap=(d.Diabetes_binary.mean()-raw.Diabetes_binary.mean())*100
    if len(d)<len(raw):
        st.caption(f"樣本占比 {len(d)/len(raw):.1%}　陽性比例差異 {gap:+.2f} 個百分點（相對全樣本）")
    with st.container(border=True):
        a,b=st.columns(2)
        col=a.selectbox("分析特徵",list(LABELS),index=list(LABELS).index("GenHlth"),
                        format_func=LABELS.get,key="explore_feature")
        metric=b.radio("比較指標",["陽性比例","樣本數","陽性數"],horizontal=True,key="explore_metric")
        summary=feature_stats(d,col)
        pct=metric=="陽性比例"
        fig=go.Figure(go.Bar(x=summary.index.astype(str),y=summary[metric],marker_color=SAGE,
                customdata=summary[["樣本數","陽性數","陽性比例"]].values,
                hovertemplate="%{x}<br>樣本 %{customdata[0]:,} 人<br>陽性 %{customdata[1]:,} 人<br>比例 %{customdata[2]:.2%}<extra></extra>"))
        fig.update_xaxes(type="category",tickfont_size=12,
                         tickangle=-90 if col in {"Age","Income","Education","BMI","MentHlth","PhysHlth"} else 0)
        fig.update_yaxes(rangemode="tozero",tickformat=".1%" if pct else ",d")
        if pct:
            fig.add_hline(y=raw.Diabetes_binary.mean(),line_dash="dot",line_color=CLAY)
        draw(f"{LABELS[col]}與{metric}",fig,260)
        if pct:
            st.caption("虛線為全樣本陽性比例。各組分母採篩選後人數。")
        if summary.樣本數.min()<30:
            st.caption("部分組別少於 30 人，比例估計較不穩定。")
        with st.expander("分組明細與下載"):
            st.dataframe(summary.style.format({"陽性比例":"{:.2%}"}))
            st.download_button("下載分組統計",summary.to_csv().encode("utf-8-sig"),f"{col}_summary.csv","text/csv")
    a,b = st.columns([1.15,1])
    with a:
        freq=d.BMI.value_counts().sort_index()
        fig=go.Figure(go.Bar(x=freq.index,y=freq,marker_color=SAGE))
        fig.update_layout(xaxis_title="BMI",yaxis_title="人數")
        draw("BMI 分布",fig)
    with b:
        sub=d.Diabetes_binary.value_counts().reindex([0,1],fill_value=0)
        draw("篩選後的問卷標籤",go.Figure(go.Pie(labels=["陰性","陽性"],values=sub,
             marker_colors=["#dce5eb",SLATE],hole=.62,sort=False,textinfo="label+percent")))
    x=d.groupby("Age").Diabetes_binary.agg(樣本數="size",陽性數="sum",陽性比例="mean")
    fig=go.Figure(go.Scatter(x=x.index,y=x.陽性比例,mode="lines+markers",line_color=SLATE,
        customdata=x.樣本數,hovertemplate="第 %{x} 級 · %{customdata:,} 人<br>陽性比例 %{y:.2%}<extra></extra>"))
    fig.update_yaxes(tickformat=".0%",rangemode="tozero")
    fig.update_xaxes(dtick=1,title="年齡分級")
    draw("年齡分級與陽性比例",fig,260)
    st.download_button("下載年齡分級統計",x.to_csv().encode("utf-8-sig"),"age_summary.csv","text/csv")
    with st.expander("特徵相關性熱力圖"):
        cols=["BMI","Age","HighBP","HighChol","GenHlth","PhysActivity","DiffWalk","Diabetes_binary"]
        mat=d[cols].corr()
        labels=[SHORT_LABELS[c] for c in cols]
        corr=go.Figure(go.Heatmap(z=mat.values,x=labels,y=labels,showscale=False,
             zmin=-1,zmax=1,colorscale=[SLATE,"#faf9f7",CLAY],texttemplate="%{z:.2f}",
             textfont_size=13,hoverongaps=False))
        corr.update_xaxes(tickmode="array",tickvals=labels,ticktext=labels,tickangle=-90)
        with st.container(key="corr_matrix"):
            draw("Pearson 相關係數",corr,445)
        st.html('<div class="matrix-hint">左右滑動查看全部欄位</div>')
        st.caption("無變異的欄位不顯示相關係數。相關性不代表因果。")


def select_rows(d,mode,value):
    if mode=="分數門檻":
        return d.分數.ge(value)
    ranks=d.groupby("折").分數.rank(method="first",ascending=False)
    return ranks.le(fold_limits(value)[d.折.to_numpy(dtype=int)-1])


def classify():
    intro("糖尿病辨識","分類模型比較 · 五折交叉驗證 · 模型分數未經機率校準")
    comp=table("model_comparison")
    a,b=st.columns(2)
    first=model_choice(a,"主模型",list(comp.index),"classification_model")
    options=[m for m in comp.index if m!=first]
    other=remember_choice(b,"對照模型",options,"reference_model","RF")
    a,b=st.columns(2)
    st.session_state.setdefault("class_mode",st.session_state.get("saved_mode","固定名額"))
    mode=a.radio("選取規則",["固定名額","分數門檻"],horizontal=True,key="class_mode")
    st.session_state.saved_mode=mode
    with b:
        if mode=="固定名額":
            value=budget_control(int(table("dataset_summary").數量["問卷筆數"]))
        else:
            st.session_state.setdefault("score_threshold",st.session_state.get("saved_threshold",.4))
            value=st.slider("分數門檻",0.,1.,step=.01,key="score_threshold")
            st.session_state.saved_threshold=value
    roc=go.Figure()
    rows=[]
    for j,m in enumerate([first,other]):
        d=load("classification_oof",m).sort_values("row_id")
        p=select_rows(d,mode,value)
        y=d.陽性.eq(1)
        tp=int((p&y).sum())
        fn=int(y.sum()-tp)
        fp=int(p.sum()-tp)
        tn=len(d)-tp-fn-fp
        if j==0:
            matrix=[[tn,fp],[fn,tp]]
        rows.append([m,int(p.sum()),tp,fn,fp,tp/y.sum(),tp/p.sum() if p.any() else None,comp.loc[m,"AUC"]])
        fpr,tpr,_=roc_curve(y,d.分數)
        idx=np.linspace(0,len(fpr)-1,min(1200,len(fpr)),dtype=int)
        color=[SLATE,SAGE][j]
        roc.add_scatter(x=fpr[idx],y=tpr[idx],mode="lines",name=m,line_color=color,line_dash="dash" if j else "solid")
        roc.add_scatter(x=[fp/(fp+tn)],y=[tp/(tp+fn)],mode="markers",marker=dict(size=11,color=color),
                        name=m+" 目前選取點",showlegend=False)
    frame=pd.DataFrame(rows,columns=["模型","標記","找出","漏判","誤報","召回率","精確率","AUC"])
    diff=rows[1][3]-rows[0][3]
    extra=rows[0][4]-rows[1][4]
    misses=f"{'少' if diff>0 else '多'}漏判 {abs(diff):,} 人" if diff else "漏判人數相同"
    false_alarms=f"誤報{'增加' if extra>0 else '減少'} {abs(extra):,} 人" if extra else "誤報人數相同"
    st.html(f'<div class="callout">{first} 相較於 {other}，<b>{misses}</b>，{false_alarms}。</div>')
    columns={
        "找出":st.column_config.Column("真陽性",help="正確辨識的陽性人數（TP）"),
        "標記":st.column_config.Column("標記人數",help="模型選入的人數，含真陽性與誤報"),
        "漏判":st.column_config.Column("漏判",help="未入選的陽性人數（FN）"),
        "誤報":st.column_config.Column("誤報",help="入選的陰性人數（FP）"),
        "召回率":st.column_config.Column("召回率",help="Recall · 真陽性數 ÷ 實際陽性數"),
        "精確率":st.column_config.Column("精確率",help="Precision · 真陽性數 ÷ 標記人數"),
        "AUC":st.column_config.Column("ROC-AUC",help="ROC 曲線下面積，衡量模型區分陽性與陰性的排序能力。")
    }
    st.dataframe(frame.style.format({"召回率":"{:.2%}","精確率":"{:.2%}","AUC":"{:.5f}"},na_rep="—"),hide_index=True,column_config=columns)
    if not frame.標記.all():
        st.caption("標記人數為零時，精確率無法計算。")
    a,b=st.columns(2)
    with a:
        roc.add_shape(type="line",x0=0,x1=1,y0=0,y1=1,line=dict(color="#9badbd",dash="dot"))
        roc.update_layout(xaxis_title="偽陽性率",yaxis_title="召回率")
        draw("ROC 曲線與操作點",roc,345,True)
    with b:
        cm=go.Figure(go.Heatmap(z=matrix,x=["預測陰性","預測陽性"],y=["實際陰性","實際陽性"],
              colorscale=["#eef2f5",SLATE],texttemplate="%{z:,}",textfont_size=19,showscale=False))
        cm.update_yaxes(autorange="reversed")
        draw(first+" · 混淆矩陣",cm,345)
    st.caption(("名額按折分配，同分按原始列序。" if mode=="固定名額"
                else "按門檻入選，兩模型的標記人數可能不同。")
               +"圓點表示目前設定，指標採完整折外預測。")
    with st.expander("基礎研究 · 隨機森林特徵重要性"):
        draw("80/20 留出法 · 前十名",bars(table("feature_importance").importance.nlargest(10),True),390)



def regression():
    intro("BMI 預測分析","留出法 · 測試集占 20% · 15 ≤ BMI ≤ 60")
    d=load("regression_predictions")
    options={"隨機森林":"rf","多重線性迴歸":"lr","未限深決策樹":"dt_of","限深決策樹":"dt_pr"}
    m=options[remember_choice(st,"迴歸模型",list(options),"bmi_model","隨機森林")]
    err=d.actual-d[m]
    r2=1-err.pow(2).sum()/d.actual.sub(d.actual.mean()).pow(2).sum()
    numbers(測試集人數=f"{len(d):,}",決定係數=f"{r2:.4f}",MAE=f"{err.abs().mean():.4f}",
            RMSE=f"{np.sqrt(err.pow(2).mean()):.4f}")
    high=err[d.actual>=40].mean()
    st.html(f'<div class="callout">BMI ≥ 40 的受訪者，模型平均{"低估" if high>0 else "高估"} <b>{abs(high):.2f}</b> 個單位。</div>')
    with st.expander("迴歸指標定義"):
        st.markdown("""**R²｜決定係數**　負值表示模型的平方誤差高於測試集平均值基準。

**MAE｜平均絕對誤差**　預測值與實際值之間的平均絕對差距。

**RMSE｜均方根誤差**　先取誤差平方的平均值，再開平方根，對大誤差較敏感。""")
    a,b=st.columns([1.2,1])
    with a:
        pts=d.sample(5000,random_state=42)
        fig=go.Figure(go.Scattergl(x=pts.actual,y=pts[m],mode="markers",marker=dict(color=SLATE,opacity=.22,size=5)))
        fig.add_shape(type="line",x0=15,x1=60,y0=15,y1=60,line=dict(color=CLAY,dash="dash"))
        fig.update_layout(xaxis_title="實際 BMI",yaxis_title="預測 BMI")
        draw("實際與預測 · 抽樣 5,000 人",fig)
    with b:
        n,edges=np.histogram(err,bins=45)
        fig=go.Figure(go.Bar(x=(edges[:-1]+edges[1:])/2,y=n,marker_color=SLATE))
        fig.add_vline(x=0,line_color=CLAY,line_dash="dash")
        fig.update_layout(xaxis_title="實際值 − 預測值",yaxis_title="人數")
        draw("全測試集殘差分布",fig)
    bins=pd.cut(d.actual,[15,18.5,25,30,35,40,61],right=False,
                labels=["15–<18.5","18.5–<25","25–<30","30–<35","35–<40","40–60"])
    shift=err.groupby(bins,observed=True).mean()
    residual = bars(shift)
    residual.update_traces(marker_color=[CLAY if x>0 else SLATE for x in shift])
    draw("各 BMI 區間平均殘差 · 左側高估，右側低估",residual,270)
    with st.expander("過擬合比較與線性係數"):
        t=table("regression_metrics")
        fig=go.Figure([go.Bar(x=t.index,y=t[col],name=col) for col in ["訓練集 R2","測試集 R2"]])
        fig.update_xaxes(tickvals=t.index.tolist(),tickangle=0,tickfont_size=11,
                         ticktext=["多重線性<br>迴歸","未限深<br>決策樹","限深<br>決策樹","隨機<br>森林"])
        draw("訓練與測試 R²",fig,340,True)
        draw("線性迴歸係數 · 原始單位",bars(table("coefficients").iloc[:,0],signed=True),600)


def clusters():
    intro("健康族群畫像","全樣本 K-Means · 11 項特徵 · 糖尿病標籤僅供分群後對照")
    t=table("cluster_profiles")
    ids=[f"{i} · {name}" for i,name in enumerate(GROUPS)]
    choice=st.radio("聚焦族群",ids,horizontal=True)
    k=ids.index(choice)
    r=t.loc[k]
    numbers(族群人數=f"{r['人數']:,.0f}",陽性比例=f"{r['真實糖尿病比例(%)']:.2f}%",
            平均BMI=f"{r.BMI:.2f}",行走困難=f"{r.DiffWalk:.2%}")
    rate=r["真實糖尿病比例(%)"]
    avg=np.average(t["真實糖尿病比例(%)"],weights=t.人數)
    st.caption(f"族群占比 {r.人數/t.人數.sum():.1%}　陽性比例差異 {rate-avg:+.2f} 個百分點（相對全樣本）")
    z=table("cluster_z")
    if st.toggle("雙族群比較",key="compare_groups"):
        other=st.selectbox("對照族群",[i for i in range(4) if i!=k],
                           format_func=lambda i:ids[i],key=f"contrast_{k}")
        compare_groups(k,other,t,z)
        return
    a,b=st.columns([1.2,1])
    with a:
        pts=load("cluster_assignments").sample(5000,random_state=42)
        fig=go.Figure()
        for i in [j for j in range(4) if j!=k]+[k]:
            g=pts[pts.cluster==i]
            fig.add_scattergl(x=g.PC1,y=g.PC2,mode="markers",name=GROUPS[i],
                marker=dict(color=COLORS[i],opacity=.76 if i==k else .18,size=6))
        fig.update_layout(xaxis_title="PC1",yaxis_title="PC2")
        draw("PCA 二維投影 · 抽樣 5,000 人",fig,360)
        ratio=table("pca_variance").ratio.sum()
        st.caption(f"前兩主成分累積解釋變異量 {ratio:.1%}。投影僅呈現部分群間差異。")
    with b:
        keys=["HighBP","HighChol","PhysActivity","DiffWalk","Smoker"]
        axes=["高血壓","高膽固醇","有運動","行走困難","吸菸史"]
        fig=go.Figure()
        for title,v,color in [("全樣本",t[keys].T.dot(t.人數)/t.人數.sum(),"#8296ad"),(GROUPS[k],r[keys],COLORS[k])]:
            fig.add_scatterpolar(r=list(v)+[v.iloc[0]],theta=axes+[axes[0]],name=title,
                                 fill="toself",line_color=color)
        fig.update_layout(polar=dict(radialaxis=dict(range=[0,1],tickformat=".0%",dtick=.5),
                          bgcolor="#f6f8fc"),margin=dict(l=48,r=48,t=28,b=30))
        draw("五項問卷回答比例",fig,360,True)
    fig=go.Figure(go.Heatmap(z=z.values.T,x=GROUPS,y=FEATURES,zmid=0,colorscale=[SLATE,"#faf9f7",CLAY],
                              texttemplate="%{z:.2f}",textfont_size=12,showscale=False,
                              hovertemplate="%{x} · %{y}<br>Z = %{z:.3f}<extra></extra>",hoverongaps=False))
    fig.update_xaxes(side="top",tickmode="array",tickvals=GROUPS,ticktext=GROUP_TICKS,tickangle=0,tickfont_size=11)
    fig.update_yaxes(autorange="reversed")
    draw("標準化特徵均值 · 正值高於全樣本平均",fig,405)
    with st.expander("分群數的選擇"):
        st.dataframe(table("cluster_selection"))
        st.caption("K=2 的輪廓係數最高。四群用於探索較細緻的畫像，群間仍有重疊。")


def advanced():
    intro("篩選策略分析","篩選效能、族群差異與特徵貢獻")
    st.session_state.setdefault("study_topic",st.session_state.get("saved_topic","規則與模型比較"))
    section=st.radio("研究主題",["規則與模型比較","篩選策略","模型與族群","特徵消融"],horizontal=True,key="study_topic")
    st.session_state.saved_topic=section
    if section=="規則與模型比較":
        budget_view(draw,numbers,SLATE,CLAY)
        return
    if section=="特徵消融":
        t=table("feature_ablation")
        st.caption("CatBoost · 13 組特徵實驗 · 每組 119,071 個名額")
        draw("漏判人數改善量 · 原始 21 欄減各實驗組",bars(t.少漏判,signed=True,integer=True),500)
        st.dataframe(t.round(5))
        st.caption("負值表示漏判增加。最佳組合僅在五折中的三折改善，尚待外部驗證。")
        return
    if section=="模型與族群":
        m=model_choice(st,"模型",list(table("model_comparison").index),"group_model")
        d=load("classification_oof",m).sort_values("row_id")
        n=budget_control(len(d))
        p=select_rows(d,"固定名額",n)
        ref=d.入選
        st.caption("對照基準為同模型、119,071 個名額。")
    else:
        opts={"A":"統一門檻 0.40","B":"按分數排序","C":"雙門檻 · 名額浮動",
              **{f"D{i}":f"保留名額 · 年輕群目標 {i}%" for i in [35,40,45,50]}}
        st.session_state.setdefault("rf_strategy",st.session_state.get("saved_rf_strategy","D35"))
        key=st.selectbox("隨機森林策略",list(opts),key="rf_strategy",format_func=lambda x:f"{x}　{opts[x]}")
        st.session_state.saved_rf_strategy=key
        d=load("strategies")
        p,ref=d[key],d.B
        st.caption("隨機森林原實驗，獨立於首頁名額。對照為 B（按分數排序）。B、D 固定 119,071 人，A、C 依門檻決定人數。")
        if p.sum()!=ref.sum():
            st.info(f"名額差異 {int(p.sum()-ref.sum()):+,} 人。兩組名額不同，不能直接歸因於排序方式。")
    pos=d.陽性.eq(1)
    hits=int((p & pos).sum())
    numbers(標記人數=f"{p.sum():,}",成功辨識=f"{hits:,}",漏判人數=f"{pos.sum()-hits:,}",誤報人數=f"{p.sum()-hits:,}")
    change=pd.DataFrame({"對照":ref[pos],"目前":p[pos]}).groupby(d.loc[pos,"群"],observed=True)
    ratios=change.mean().sort_index()
    delta=change.sum().sort_index()
    diff=delta.目前-delta.對照
    st.html(f'<div class="callout">辨識人數差異　較年輕活躍群 <b>{diff.iloc[1]:+,}</b> 人，其他三群合計 <b>{diff.sum()-diff.iloc[1]:+,}</b> 人，整體 <b>{diff.sum():+,}</b> 人。</div>')
    fig=go.Figure([go.Bar(name=col,x=GROUPS,y=ratios[col],texttemplate="%{y:.2%}",marker_color=color)
                   for col,color in [("對照","#aab9c5"),("目前",SLATE)]])
    fig.update_yaxes(tickformat=".0%",range=[0,1.12])
    fig.update_xaxes(tickvals=GROUPS,ticktext=GROUP_TICKS,tickangle=0,tickfont_size=11)
    draw("各族群召回率 · 逐折重新分群",fig,360,True)
    st.caption(f"整體召回率 {hits/pos.sum():.2%}　精確率 {hits/p.sum():.2%}。僅模擬問卷標籤辨識，未評估實際到檢效果。")
    if section=="篩選策略":
        strategies=table("strategy_metrics")
        fixed=strategies.loc[["B","D35","D40","D45","D50"]]
        curve=go.Figure(go.Scatter(x=fixed.年輕召回率,y=fixed.召回率,mode="lines+markers+text",
            text=fixed.index,textposition="top center",line_color=SLATE,
            marker=dict(size=11,color=[CLAY if v==key else SLATE for v in fixed.index]),
            hovertemplate="年輕群 %{x:.2%}<br>整體 %{y:.2%}<extra></extra>"))
        curve.update_xaxes(title="較年輕活躍群召回率",tickformat=".0%",range=[.22,.54])
        curve.update_yaxes(title="整體召回率",tickformat=".1%",range=[.872,.885])
        draw("固定名額下的召回率權衡 · 縱軸局部放大",curve,300)
        st.caption("B 為分數排序。D 後的數字為內層召回率目標，座標為外折實測值。")
        st.dataframe(strategies.rename(index=opts).round(4))
    else:
        st.caption("原實驗參考表 · 各模型均固定為 119,071 個名額")
        st.dataframe(table("model_comparison").round(4))


@st.cache_resource(show_spinner=False)
def scenario_model(model_stamp,meta_stamp):
    return read_model()


def update_base(action):
    state=st.session_state
    if action=="save":
        state.sim_base=state.sim_current.copy()
    elif action=="restore":
        state.sim_current=state.sim_base.copy()
    else:
        state.sim_name=state.sim_choice
        state.sim_current=PRESETS[state.sim_name].copy()
        state.sim_base=state.sim_current.copy()
    for col,value in state.sim_current.items():
        state["answer_"+col]=value


def answer(col):
    key="answer_"+col
    st.session_state.setdefault(key,st.session_state.sim_current[col])
    label={"Income":"家庭年收入（美元）","Education":"教育程度","Age":"年齡（歲）",
           "PhysActivity":"近 30 天有運動（工作外）"}.get(col,LABELS[col])
    if col in BOUNDS:
        value=st.number_input(label,*BOUNDS[col],step=1,key=key)
    else:
        value=st.selectbox(label,list(CATEGORIES[col]),format_func=CATEGORIES[col].get,key=key)
    st.session_state.sim_current[col]=value


def scenario_view():
    state=st.session_state
    state.setdefault("sim_name",next(iter(PRESETS)))
    state.setdefault("sim_current",PRESETS[state.sim_name].copy())
    state.setdefault("sim_base",state.sim_current.copy())
    state.setdefault("sim_choice",state.sim_name)
    intro("健康條件模擬","CatBoost 情境比較 · 分數差異為目前值減基準值")
    st.caption("僅供假設情境分析。分數未經校準，不能推算個人患病機率或行為改變的效果。")
    files=[MODEL_DIR/"catboost_fold1.cbm",MODEL_DIR/"scenario.json"]
    model,meta=scenario_model(*(f.stat().st_mtime_ns for f in files))
    controls,results=st.columns([1,1.08],gap="medium")
    with controls:
        with st.container(border=True):
            st.selectbox("載入示例",list(PRESETS),key="sim_choice",on_change=update_base,args=("preset",))
            st.caption("切換示例將重設問卷及基準。")
            for pair in [("Age","Sex"),("BMI","GenHlth"),("HighBP","HighChol"),("PhysActivity","Smoker")]:
                for panel,col in zip(st.columns(2),pair):
                    with panel:
                        answer(col)
            with st.expander("其他 13 項條件"):
                pair=st.columns(2)
                for idx,col in enumerate(list(LABELS)[8:]):
                    with pair[idx%2]:
                        answer(col)
            a,b=st.columns(2)
            a.button("恢復基準條件",key="restore",on_click=update_base,args=("restore",),width="stretch")
            b.button("重設為原示例",key="reset",on_click=update_base,args=("preset",),width="stretch")
    base,now=state.sim_base,state.sim_current
    changed=[c for c in LABELS if base[c]!=now[c]]
    scores,groups=infer(model,meta,pd.DataFrame([base,now]))
    delta=scores[1]-scores[0]
    profiles=table("cluster_profiles")
    with results.container(key="readout"):
        with st.container(border=True):
            st.markdown("**CatBoost 模型分數**")
            for label,score,color in zip(["基準","目前"],scores,[SLATE,CLAY]):
                st.html(f"""<div class="simrow"><span>{label}</span><b>{score:.4f}</b></div>
                <div class="simtrack"><div style="width:{score*100:.4f}%;background:{color}"></div></div>""")
            st.html(f'<div class="simscore">分數變化 <b>{delta:+.4f}</b><small>變更 {len(changed)} 項</small></div>')
            if changed:
                def value(c,v):
                    return CATEGORIES.get(c,{}).get(v,str(v))
                st.dataframe(pd.DataFrame([{"調整項目":LABELS[c],"基準":value(c,base[c]),
                    "目前":value(c,now[c])} for c in changed]),hide_index=True,height=min(218,42+36*len(changed)))
            else:
                st.caption("目前條件與基準相同。")
            st.button("設為新基準",key="save",type="primary",on_click=update_base,
                      args=("save",),disabled=not changed,width="stretch")
        with st.container(border=True):
            g=groups[1]
            rate=profiles.loc[g,"真實糖尿病比例(%)"]
            st.markdown(f"**目前所屬族群　{GROUPS[g]}**")
            st.write(f"群內樣本 {profiles.loc[g,'人數']:,.0f} 人　陽性比例 {rate:.2f}%")
            st.caption(f"基準族群為{GROUPS[groups[0]]}。比例取自全樣本分群統計。")
        st.caption("模型來源為研究 03 第一折。輸入僅保留於本次連線。")


def compare_groups(k,other,t,z):
    a,b=GROUPS[k],GROUPS[other]
    rate="真實糖尿病比例(%)"
    gap=t.loc[other,rate]-t.loc[k,rate]
    st.html(f'<div class="callout">陽性比例　{a} <b>{t.loc[k,rate]:.2f}%</b>　'
            f'{b} <b>{t.loc[other,rate]:.2f}%</b>　對照群減聚焦群 <b>{gap:+.2f}</b> 個百分點</div>')
    keys=["HighBP","HighChol","PhysActivity","DiffWalk","Smoker"]
    axes=FEATURES[-5:]
    radar=go.Figure()
    for i in [k,other]:
        v=t.loc[i,keys].tolist()
        radar.add_scatterpolar(r=v+v[:1],theta=axes+axes[:1],fill="toself",
            line_color=COLORS[i],name=GROUPS[i],hovertemplate="%{theta} %{r:.2%}<extra>%{fullData.name}</extra>")
    radar.update_layout(polar=dict(radialaxis=dict(range=[0,1],tickformat=".0%",dtick=.5)),
                        margin=dict(l=60,r=60,t=30,b=45))
    diff=(z.loc[other]-z.loc[k]).rename(dict(zip(z.columns,FEATURES)))
    diff=diff.loc[diff.abs().sort_values(ascending=False).index]
    left,right=st.columns([1,1.2])
    with left:
        draw("五項問卷回答比例",radar,410,True)
    with right:
        draw("標準化差異 · 對照群減聚焦群",bars(diff,signed=True),410)
    st.caption("單位為全樣本標準差，正值表示對照群較高。")
    rows=[]
    for col,label in [("人數","人數"),(rate,"陽性比例 (%)"),*zip(z.columns,FEATURES)]:
        scale=100 if col in keys else 1
        v,w=t.loc[[k,other],col]*scale
        rows.append([label+(" (%)" if col in keys else ""),v,w,w-v])
    frame=pd.DataFrame(rows,columns=["指標",a,b,"差值"])
    st.dataframe(frame.round(2),hide_index=True)
    st.caption("比例欄顯示百分比，差值為百分點。年齡與收入採問卷分級，身心不適以天數表示。")
    st.download_button("下載兩群比較表",frame.round(4).to_csv(index=False).encode("utf-8-sig"),
                       f"groups_{k}_{other}.csv","text/csv")


VIEWS = [explore,classify,regression,clusters,advanced,scenario_view]
