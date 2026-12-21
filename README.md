# 美國 CDC 健康問卷分析
## 糖尿病辨識與篩選策略比較

如果只能邀請 46.94% 的受訪者，依問卷特徵排序能涵蓋多少已知陽性個案？這份研究使用 253,680 份問卷，以相同名額比較三種簡單規則與五種分類模型，再檢查不同健康族群的漏判差距。

**固定 119,071 個名額時，CatBoost 辨識出 31,346 筆陽性問卷，比 BMI 優先的期望值多約 6,339 筆。** 整體召回率為 88.68%，較年輕活躍群只有 30.75%。這些是歷史問卷的內部驗證結果，無法估算新增確診人數。

[研究報告](docs/研究報告.md) · [七頁展示截圖](docs/展示截圖.md) · [資料與指標字典](results/README.md) · [自動驗收](scripts/verify_release.py)

![研究總覽，固定名額下的陽性辨識人數](docs/layout-audit/verified-1280-overview.png)

## 如何解讀結果

| 同一名額下的排序方法 | 辨識陽性人數 | 召回率 |
|---|---:|---:|
| 隨機選取 | 約 16,591 | 46.94% |
| 年齡分級優先 | 約 23,485 | 66.44% |
| BMI 優先 | 約 25,007 | 70.75% |
| 隨機森林 | 31,168 | 88.18% |
| CatBoost | 31,346 | 88.68% |

前三項依隨機抽選或同分抽選計算期望值。模型使用五折交叉驗證的折外分數，各折分配相同或相差一人的名額。每筆問卷只在未參與訓練時接受評估。119,071 是初始實驗得到的比較基準，並非實際政府預算。

**建議展示路徑**

1. 在「研究總覽」切換名額，對照 CatBoost、BMI 優先及年齡優先。觀察四群的召回率如何改變。
2. 在「篩選策略分析」比較固定名額的 B 與 D35。這組實驗使用隨機森林，將部分名額優先保留給較年輕活躍群。
3. 在「健康族群畫像」對照兩群的健康特徵，再到「健康條件模擬」修改單一輸入，觀察模型分數差異。模擬僅供理解模型行為。

| 分類模型 | 健康族群畫像 |
|---|---|
| ![分類比較與混淆矩陣](docs/layout-audit/verified-1280-classification.png) | ![全樣本 PCA 與雷達圖](docs/layout-audit/verified-1280-groups.png) |

## 啟動正式版

正式入口為 [dashboard_integrated/app.py](dashboard_integrated/app.py)。請從專案根目錄執行。以下指令使用 Windows PowerShell，驗證環境為 Windows x64 與 CPython 3.14.10。

**既有工作區**已包含資料、模型和預測結果。若服務已在執行，直接開啟 [本機首頁](http://127.0.0.1:8519/)。否則執行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard_integrated/app.py --server.port 8519
```

**首次從 GitHub 取得專案**時，在新下載的專案根目錄依序執行以下指令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe -X utf8 scripts/run_phase2.py
.\.venv\Scripts\python.exe -X utf8 scripts/build_scenario.py
.\.venv\Scripts\python.exe -X utf8 scripts/verify_release.py
.\.venv\Scripts\python.exe -m streamlit run dashboard_integrated/app.py --server.port 8519
```

首次下載套件與問卷需要網路。資料腳本會核對 SHA-256，遇到不同版本會停止。重建研究會重新訓練八份 Notebook 中的模型，並更新該目錄內的 Notebook 輸出與 results。若只想複查現有成果，單獨執行 `scripts/verify_release.py` 即可。請勿使用 Python 的 `-O` 模式，驗收依賴斷言。

## 專案結構

| 路徑 | 用途 |
|---|---|
| [notebooks/](notebooks/) | 資料探索、分類、BMI 迴歸、分群與四份交叉研究 |
| [dashboard_integrated/](dashboard_integrated/) | 七頁正式展示程式、Plotly 圖表與操作測試 |
| [scripts/](scripts/) | 下載、重建研究、儲存模型與驗收 |
| [results/](results/) | 彙整表與圖表。逐筆預測及模型在本機重建 |
| [docs/](docs/) | 研究方法、成果、截圖與驗收依據 |

## 資料與限制

[CDC Diabetes Health Indicators，UCI 891](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) · [資料集 DOI](https://doi.org/10.24432/C53919)

依 UCI 欄位說明，`Diabetes_binary = 1` 包含糖尿病前期或糖尿病。研究未套用調查權重，13.93% 僅描述此樣本。模型分數未經機率校準，無法估計個人未來患病機率。使用資料時請遵循來源網站的授權及致謝說明。

儲存庫只收錄正式介面、研究程式、彙整結果與展示截圖。原始問卷、逐筆預測和模型可依上方步驟在本機重建。
