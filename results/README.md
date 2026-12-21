# 第二階段成果索引

正式展示入口為 [dashboard_integrated/app.py](../dashboard_integrated/app.py)。原始碼包只附彙整結果與圖表，請依 [重建步驟](../README.md) 產生逐筆預測與模型。情境模擬讀取 models/catboost_fold1.cbm 與 models/scenario.json，分別提供第一折模型及分群所需的欄位順序、標準化參數與群中心。

CSV 使用 UTF-8 BOM。Parquet 用 pandas 與 pyarrow 讀取。所有 row_id 皆為 data/cdc_diabetes_891.csv 的零起始資料列位置，不含標頭。切勿重新排序來源後再串接。逐筆預測供本機研究，展示時只顯示彙整資料。

| 分析與適用範圍 | tables 內的 CSV（省略副檔名） | predictions 內的 Parquet |
|---|---|---|
| 01 全樣本 | dataset_summary、labels、descriptive、versions | — |
| 02 分類留出集 | classification_metrics、threshold_analysis、feature_importance | classification_holdout |
| 03 BMI 留出集 | regression_metrics、regression_errors、coefficients | regression_predictions |
| 04 全樣本分群 | cluster_profiles、cluster_z、cluster_centers、cluster_selection、pca_variance | cluster_assignments |
| 進階 01 固定門檻 | subgroup_metrics、fold_centers | rf_oof |
| 進階 02 門檻與名額分配 | strategy_metrics、strategy_thresholds | strategies |
| 進階 03 固定名額五模型 | model_comparison | classification_oof |
| 進階 04 固定名額十三組特徵 | feature_ablation | ablation_oof |

## 欄位與重算規則

- 問卷陽性指二分類檔的 1。對照原作者三分類資料，4,631 筆前期均歸入 0，詳見[標籤核對](../docs/研究報告.md)。為相容舊版，cluster_profiles 的「真實糖尿病比例(%)」保留舊欄名，意義為各群問卷陽性比例，未經臨床複核。

- cluster_centers 是模型的標準化群中心，供距離計算。cluster_z 是最後分配各群的實際標準化平均，供特徵熱力圖使用。演算法達到停止容許值時兩者可能略有不同。

- 分類留出集的 actual 是真實標籤。base、lr、rf 分別為基準邏輯斯、平衡邏輯斯、平衡隨機森林的類別 1 分數，後綴 _pred 為模型預設分類。特徵重要性只屬於此處的隨機森林。
- BMI 僅保留 15 至 60，actual 是實際 BMI，lr、dt_of、dt_pr、rf 依序為線性、未限深樹、限深樹與森林。殘差為 actual 減預測值。勿用篩選後的新索引串接。
- 全資料 cluster 只用於畫像與 PCA。進階研究的「族群」或「群」由各訓練折獨立擬合，依中心特徵命名，不能用全資料群號覆蓋。
- 除明標 (%) 的欄位外，比例使用 0 到 1。分數用於排序，未經機率校準。折外資料按 row_id 對照；多模型、消融表使用「模型」與 row_id 聯合識別。
- 進階 01 及策略 A 使用分數 ≥ 0.40。策略 B 與研究 03、04 依折內分數降序排列，同分按 row_id 遞增，第一折 23,815 人，其餘每折 23,814 人。直接全表取前 119,071 人會得到不同結果。
- 策略 C 套用內層估得的兩個分數門檻，名額浮動。D35、D40、D45、D50 的數字是年輕活躍群內層召回率目標，外層以對應保留名額與分數遞補。策略表各布林欄可直接計算實際入選結果。
- figures 的檔名為正式 Notebook 次序與圖序。01 至 04 分別為 EDA、分類、迴歸、分群。互動圖表應從資料重繪。

