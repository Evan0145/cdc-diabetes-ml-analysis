# CDC Diabetes ML Analysis · 美國 CDC 健康問卷分析

![Python 3.14、scikit-learn、CatBoost、Streamlit、Plotly](assets/stack.svg)

## Project Overview

**在相同邀請名額下，模型比單看 BMI 多辨識多少陽性個案？哪些族群仍容易被漏判？**

這份研究以 253,680 份健康問卷比較三種篩選規則與五種分類模型。固定 119,071 個名額時，CatBoost 辨識出 31,346 筆陽性問卷，比 BMI 優先的期望值多約 **6,339 筆**。整體召回率為 **88.68%**，較年輕活躍群卻只有 **30.75%**。

陽性採原始二分類檔的 1。逐列核對後，糖尿病前期歸入 0。詳見[標籤核對與來源差異](docs/研究報告.md)。

*At the same invitation capacity, CatBoost identified about 6,339 more survey positives than BMI ranking. Recall varied substantially across subgroups, from 30.75% to 98.48%.*

## Dashboard Preview

[七頁桌機與手機截圖](docs/展示截圖.md) · [本機執行](#getting-started) · [研究報告](docs/研究報告.md)

[![研究總覽，CatBoost 與三種篩選規則在固定名額下的辨識人數](docs/layout-audit/verified-1280-overview.png)](docs/展示截圖.md)

首頁的名額滑桿會同步更新整體辨識人數與四群召回率。將名額降至全樣本的 10%（25,368 人），CatBoost 可辨識 12,382 筆陽性問卷，較年輕活躍群的召回率則降至 0.03%。

| 分類模型比較 | 健康族群畫像 |
|---|---|
| [![模型效能、ROC 曲線與混淆矩陣](docs/layout-audit/verified-1280-classification.png)](docs/layout-audit/verified-1280-classification.png) | [![全樣本 PCA 投影與族群特徵雷達圖](docs/layout-audit/verified-1280-groups.png)](docs/layout-audit/verified-1280-groups.png) |

## Key Findings

### 比較基準決定了改善幅度

| 篩選方式 | 辨識陽性人數 | 召回率 |
|---|---:|---:|
| 隨機選取 | 約 16,591 | 46.94% |
| 年齡分級優先 | 約 23,485 | 66.44% |
| BMI 優先 | 約 25,007 | 70.75% |
| 隨機森林 | 31,168 | 88.18% |
| **CatBoost** | **31,346** | **88.68%** |

前三項按隨機抽選或分界同分抽選計算期望值。CatBoost 與隨機森林都使用 21 欄，兩者相差 **178 人**。與 BMI 優先的差距同時包含輸入資訊與演算法的差異，不能全部歸功於模型複雜度。[五模型完整結果](results/tables/model_comparison.csv)

### 整體召回率掩蓋了族群落差

CatBoost 漏判的 4,000 人中，有 2,173 人來自較年輕活躍群。該群的 3,138 名陽性者僅有 965 人入選。「較年輕活躍」是分群特徵的描述，沒有固定的年齡界線。

另一項[隨機森林名額分配實驗](results/tables/strategy_metrics.csv)比較分數排序（B）與優先保留部分名額（D35）。D35 讓較年輕活躍群多辨識 251 人，其他三群合計少辨識 266 人，整體少辨識 15 人。這項取捨說明為何需要同時報告總人數與分群結果。

## System Architecture

```mermaid
flowchart TD
    A["UCI 891 健康問卷"] --> B["資料品質檢查與探索"]
    B --> C["分層五折切分"]
    C --> D["分類模型與折外分數"]
    C --> E["訓練折標準化與 K-Means 分群"]
    D --> F["固定名額排序與族群漏判分析"]
    E --> F
    B --> G["獨立分析：BMI 迴歸與全樣本分群"]
    F --> H["CSV 彙整表與 Parquet 預測"]
    G --> H
    H --> I["Streamlit 互動分析"]
    D --> J["第一折 CatBoost 模型"]
    J --> I
```

## Technology Stack

| 工具 | 在專案中的用途 |
|---|---|
| Python、pandas、NumPy | 檢查資料品質、計算規則基準與分組誤差 |
| scikit-learn | 分層切分、分類與迴歸基準、K-Means 和 PCA |
| CatBoost、LightGBM、XGBoost | 與隨機森林、HistGradientBoosting 比較固定名額下的辨識效能 |
| PyArrow、Streamlit、Plotly | 讀取逐筆預測，即時重算策略結果並繪製互動圖表 |

## Core Methodology

- **公平比較名額**　119,071 來自隨機森林分數門檻 0.40 的標記數。各折分配的名額最多相差一人，模型同分時依原始列順序選取。[排序程式](dashboard_integrated/benchmarks.py)
- **避免資料洩漏**　每筆問卷只由未見過它的模型評分。族群效能分析在各訓練折擬合標準化與分群模型，再指派保留折。保留名額由內層三折估算，外層五折評估。[進階研究](notebooks/05_進階研究/)
- **檢查模型限制**　[特徵消融實驗](results/tables/feature_ablation.csv)中，移除 BMI 後多漏判 582 人。反過來用問卷估計 BMI，[隨機森林迴歸](notebooks/03_BMI迴歸.ipynb)的測試 R² 只有 0.1952。兩個任務獨立建模。

## Validation

[驗收程式](scripts/verify_release.py)從逐筆輸出重算分類與迴歸指標，核對折外預測、50,736 筆情境模型分數及 253,680 筆分群指派。[介面測試](dashboard_integrated/verify.py)涵蓋七頁操作、名額連動、12 組雙族群比較及五個問卷示例。

## Limitations

- [UCI 欄位文字](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)與實際編碼有出入。與[原作者的三分類檔](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)核對，只有 `Diabetes_012 = 2` 對應二分類陽性。樣本未套用調查權重，辨識數不能推算新增確診或未來發病人數。
- 全樣本四群的輪廓係數為 0.1597，族群有重疊。全樣本畫像與逐折分群的成員可能不同。
- 多次比較使用同一份資料，結果仍需外部驗證。情境模擬採第一折模型，分數未經機率校準，不能推論個人患病機率或介入效果。

## Getting Started

正式入口為 [dashboard_integrated/app.py](dashboard_integrated/app.py)。以下指令在專案根目錄以 Windows PowerShell 執行，驗證環境為 Windows x64、CPython 3.14.10。

<details>
<summary>首次安裝與重建資料</summary>

儲存庫提供研究程式、彙整表、圖表與展示截圖。原始問卷、逐筆預測與模型在本機建立。首次下載需要網路，資料腳本會驗證 SHA-256。重建會重新執行八份 Notebook，更新其輸出與 `results/`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe -X utf8 scripts/run_phase2.py
.\.venv\Scripts\python.exe -X utf8 scripts/build_scenario.py
.\.venv\Scripts\python.exe -X utf8 scripts/verify_release.py
```

驗收成功時最後一行為 `PASS release`。請保留 Python 斷言，勿以 `-O` 執行。

若要重新核對標籤，另執行 `.\.venv\Scripts\python.exe -X utf8 scripts/verify_labels.py`。此步驟會從 Kaggle 讀取比對資料，不改寫訓練資料。也可加上 `--zip` 指定已下載的原作者 ZIP。

</details>

完成重建後，執行以下指令並開啟 [本機 Dashboard](http://127.0.0.1:8519/)。

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard_integrated/app.py --server.port 8519
```

## Documentation

[研究 Notebook](notebooks/) · [研究報告](docs/研究報告.md) · [資料與指標字典](results/README.md) · [重建與測試腳本](scripts/)

資料來源為 [CDC Diabetes Health Indicators，UCI 891](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)（[DOI 10.24432/C53919](https://doi.org/10.24432/C53919)）。使用資料時請遵循來源網站的授權及致謝說明。
