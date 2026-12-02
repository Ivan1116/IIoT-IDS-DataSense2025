<div align="center">

# Feature-Efficient Industrial IoT Intrusion Detection

**Extra Trees · Optimized XGBoost · CIC IIoT 2025 DataSense**

基於 Extra Trees 與最佳化 XGBoost 之工業物聯網入侵偵測特徵效率研究

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-EB6A26) ![Dataset](https://img.shields.io/badge/Dataset-DataSense%202025-087E8B) ![Features](https://img.shields.io/badge/Features-71%20to%2015-126B56)

[研究成果比較網頁（HTML 原始檔）](docs/index.html) · [最終測試數據](results/11_final_test_metrics.csv) · [參考論文](https://doi.org/10.1109/IMCET69180.2026.11503733)

</div>

## 01 · Overview 研究概述

本專題延伸 Hindawi et al. (2026) 的 Extra Trees + XGBoost 入侵偵測方法，將原研究使用的 CICIoT2023 更換為 CIC IIoT 2025 DataSense，探討降低輸入特徵數量後的分類效能、泛化能力與運算成本。

| 主要成果 | 數值 |
|:--|--:|
| 資料集樣本數（1 秒窗口） | 227,191 |
| 候選特徵 → 選定特徵 | 71 → 15 |
| 特徵縮減率 | **78.87%** |
| Binary Top 15 Accuracy / Macro F1 | **94.59% / 94.21%** |
| Multi-class Top 15 Accuracy / Macro F1 | **93.66% / 90.48%** |
| Binary Top 15 ROC-AUC / FAR | 0.9598 / 0.24% |

> 上述效能為保留的隨機測試集結果；不是跨裝置、跨場次或零日攻擊的驗證結果。特徵縮減也不等於全面降低運算成本。

## 02 · Dataset 資料集

- [CIC IIoT 2025 DataSense CSV Mirror](https://www.kaggle.com/datasets/baderbotaiban/cic-iiot-2025-datasense-csv-mirror)
- 主要實驗使用 `attack_samples_1sec.csv` 與 `benign_samples_1sec.csv`，不混合不同時間窗口的資料。
- 94 個原始欄位排除標籤、識別資訊與原始列表欄位後，保留 71 個候選數值特徵。
- 以 label2 進行分層隨機切分（seed = 42）：訓練 159,033、驗證 34,079、測試 34,079（70/15/15）。

| Class | Samples |
|:--|--:|
| Benign | 136,800 |
| Bruteforce | 1,868 |
| DDoS | 18,056 |
| DoS | 18,420 |
| Malware | 7,541 |
| MITM | 8,062 |
| Recon | 33,648 |
| Web | 2,796 |
| **Total** | **227,191** |

![Multiclass dataset distribution](figures/02_multiclass_distribution.png)

## 03 · Methodology 研究架構

```mermaid
flowchart TD
  A[DataSense 2025 CSV] --> B[Clean numeric features and encode labels]
  B --> C[Stratified train / validation / test]
  C --> D[Train-only preprocessing]
  D --> E[Extra Trees feature ranking]
  E --> F[Two-stage GridSearchCV for XGBoost]
  F --> G[Feature ablation and validation selection]
  G --> H[Multi-class Top 15]
  G --> I[Independent binary Top 15 experiment]
  H --> J[Frozen models: held-out test]
  I --> J
  G --> K[Development-only supplementary evaluations]
  K --> L[Hash / time split, window sensitivity, CPU benchmark]
```

架構為實驗流程示意；二元分類獨立重做特徵選擇，不是八類模型的串接。最佳化 CV 內重新擬合前處理及特徵選擇，最後使用未參與模型選擇的測試集評估已保存模型。

| Final ablation / binary XGBoost settings | Value |
|:--|:--|
| learning_rate | 0.1 |
| max_depth | 8 |
| n_estimators | 300 |
| subsample | 0.9 |
| colsample_bytree | 0.8 |
| reg_alpha / reg_lambda | 1 / 1 |
| tree_method / training device | hist / CUDA |
| random_state | 42 |

二元模型沿用此設定，未獨立重新搜尋。Full 71 的最終消融模型也採相同設定以控制變因。

![Feature ablation](figures/14_feature_ablation_performance.png)

## 04 · Final results 最終實驗結果

**Frozen models · 34,079 held-out samples · 1-second windows**

| Model | Features | Accuracy | Macro F1 | FAR | Attack DR |
|:--|--:|--:|--:|--:|--:|
| Random Forest | 71 | 93.50% | 90.80% | 1.13% | 86.91% |
| KNN | 71 | 90.47% | 79.14% | 0.56% | 80.78% |
| Multi XGBoost Full | 71 | 94.09% | 91.52% | 0.18% | 86.85% |
| Multi XGBoost Top 25 | 25 | 93.80% | 90.77% | 0.16% | 86.62% |
| **Multi XGBoost Top 15** | **15** | **93.66%** | **90.48%** | **0.14%** | **86.57%** |
| Binary XGBoost Full | 71 | 94.65% | 94.28% | 0.25% | 86.93% |
| Binary XGBoost Top 25 | 25 | 94.64% | 94.27% | 0.22% | 86.86% |
| **Binary XGBoost Top 15** | **15** | **94.59%** | **94.21%** | **0.24%** | **86.76%** |

FAR = FP / (FP + TN)；Attack DR = TP / (TP + FN)。八類模型的 FAR/DR 將所有攻擊類合併計算。SVM 僅使用較小訓練子集，未納入此正式測試比較。

### Multi-class performance
![Multi-class final comparison](figures/36_final_multi_comparison.png)

### Binary performance
![Binary final comparison](figures/37_final_binary_comparison.png)

### Top 15 confusion matrices

| Multi-class | Binary |
|:--:|:--:|
| ![Multi-class confusion matrix](figures/38_final_multi_top15_confusion.png) | ![Binary confusion matrix](figures/39_final_binary_top15_confusion.png) |

[完整測試集指標 CSV](results/11_final_test_metrics.csv) · [原始輸出 TXT](results/11_Final_Evaluation_output.txt)

## 05 · Comparison with the reference paper 原論文比較

| Item | Hindawi et al. (2026) | This project |
|:--|:--|:--|
| Dataset | CICIoT2023 | DataSense 2025 |
| Samples | 2,625,447 retained | 227,191 |
| Multi-class labels | 34 | 8 |
| Feature selection | Extra Trees | Extra Trees |
| Features | 47 → 25 | 71 → 15 |
| Feature reduction | 46.81% | 78.87% |
| Multi-class accuracy | 99.25% | 93.66% |
| F1 | 99.20% (averaging not specified in Table V) | 90.48% (Macro) |
| Additional studies | Original IoT simulator deployment | Ablation, binary classification, hash/time grouping, 1–10 s windows, corrected CPU benchmark |

資料集、標籤與評估設定不同，並列數值不構成公平模型排名。

完整比較網頁：[docs/index.html](docs/index.html)（可下載後以瀏覽器開啟；GitHub Pages 啟用後可直接瀏覽網站）。

## 06 · Supplementary experiments 延伸實驗

### Generalization (validation only)

| Split | Multi Top 15 Macro F1 | Binary Top 15 Macro F1 |
|:--|--:|--:|
| Stratified random | 90.67% | 93.97% |
| Hash group | 95.69% | 98.08% |
| 5-minute time group | 82.23% | 92.75% |

![Time-group and hash-group evaluation](figures/24_generalization_multi_f1.png)

Hash group 的樣本分布不同，較高分數不能視為證明泛化改善。時間分組並非未見裝置、場次或未來時間的獨立測試。

### Time-window sensitivity (validation only)
![Window analysis](figures/27_window_binary_f1.png)

各窗口獨立訓練；窗口長度改變時，保留的樣本數及組成也改變，不做因果推論。

### CPU resource benchmark (corrected 10b)
![Corrected latency](figures/30b_resource_latency.png)

10b 使用 CPU affinity、相同驗證資料、延長 CPU 量測時間，區分 model-only 與 selected preprocessing + model。Top 15 並未穩定降低延遲或記憶體。未包含封包擷取與特徵計算成本。

> 舊版第 10 階段及圖 30–35 的資源量測已由 10b 取代；正式報告請使用 30b–35b 與 `results/10b_Resource_Evaluation_output.txt`。

## 07 · Repository structure 專案結構

```text
IIoT-IDS-DataSense2025/
├── src/             # Notebook 01–12, 10b, Streamlit demo
├── configs/         # Feature sets and model configurations
├── results/         # TXT, CSV and protocol records
├── figures/         # Experimental figures
├── docs/index.html  # Paper comparison website
├── environment.yml  # Conda environment specification
├── requirements.txt # Python package list
└── README.md
```

01–06 亦有根目錄副本；建議以 `src/` 內的整套 Notebook 為主。資料集、模型及快取未納入版本控制，因此 clone 後無法直接執行最終評估或 Dashboard，必須先補齊實驗產物。

## 08 · Reproduction 執行教學

原實驗環境：Windows、Python 3.11、XGBoost 3.2.0、scikit-learn 1.9.1；模型訓練使用 CUDA，10b 與 Demo 使用 CPU。原 Notebook 部分寫死 `C:\IIoT_IDS_DataSense2025`，請使用相同路徑或調整各 Notebook 的 ROOT 設定。

```powershell
git clone https://github.com/Ivan1116/IIoT-IDS-DataSense2025.git C:\IIoT_IDS_DataSense2025
cd C:\IIoT_IDS_DataSense2025
conda env create -f environment.yml
conda activate datasense2025
python -m ipykernel install --user --name datasense2025 --display-name "Python (DataSense 2025)"
jupyter lab
```

如果同名環境或專案目錄已存在，不需重建。環境檔可能包含平台相關套件，其他平台需調整；上述安裝流程未在全新電腦重新驗證。沒有 CUDA 的環境需修改訓練設定。

將 DataSense CSV 解壓到 `dataset/raw/`，並確認 01、09 Notebook 的檔案路徑與實際解壓結構相符。

| Order | Notebook in `src/` | Purpose |
|:--|:--|:--|
| 01 | `01_Data_Inspection.ipynb` | Data inspection |
| 02 | `02_Data_Preprocessing.ipynb` | Train-only preprocessing and split |
| 03 | `03_XGBoost_Training.ipynb` | Initial XGBoost |
| 04 | `04_Baseline_Comparison.ipynb` | Baselines |
| 05 | `05_XGBoost_Optimization.ipynb` | Grid search |
| 06 | `06_Feature_Ablation_Study.ipynb` | Feature ablation |
| 07 | `07_Binary_Classification.ipynb` | Independent binary IDS |
| 08 | `08_Generalization_Evaluation.ipynb` | Group split evaluation |
| 09 | `09_Time_Window_Analysis.ipynb` | 1–10 s window experiments |
| 10b | `10b_Resource_Evaluation_Corrected.ipynb` | Corrected resource benchmark |
| 11 | `11_Final_Evaluation.ipynb` | Held-out test |
| 12 | `12_RealTime_IDS_Demo.ipynb` | Offline feature replay |

### IDS dashboard

完成前置實驗、保存模型及資料後，在專案根目錄執行：

```powershell
conda activate datasense2025
python -m pip install streamlit
python -m streamlit run src/12_ids_dashboard.py
```

瀏覽本機 Streamlit 網址（通常為 `http://localhost:8501`）。也可直接執行 Notebook 12。這是已擷取驗證集特徵的離線重播，不是實際網路封包擷取；需要本機 `models/` 與 `dataset/processed/` 產物。

## 09 · Key findings & limitations 研究貢獻與限制

- 71 → 15：特徵減少 78.87%，Binary Macro F1 在同一測試集僅降低 0.07 個百分點；Multi Macro F1 降低 1.04 個百分點，略超出驗證集選擇時設定的 1 pp 容忍值，沒有依測試集重新選特徵。
- Binary Top 15 漏報 1,795 / 13,559 筆攻擊（13.24%），仍需改善攻擊偵測率。
- 原始隨機測試集約 35.33% 的 71 維特徵向量與訓練集相同；不代表測試集已做到場次、裝置或時間隔離。
- 時間分組下八類模型表現下降，尤其 Brute Force。結果顯示需要更嚴格的獨立資料驗證。
- 未證明全面的運算成本縮減，亦未在真實低資源 IIoT 裝置上完成部署驗證。

## 10 · References

Hindawi, A., Al Halabi, O., Al Sabouh, S., Naffah, F., & El Arid, A. (2026). *An Efficient AI-Driven Intrusion Detection System for Resource-Constrained IoT Environments*. IEEE IMCET. [DOI: 10.1109/IMCET69180.2026.11503733](https://doi.org/10.1109/IMCET69180.2026.11503733).

Dataset: [CIC IIoT 2025 DataSense CSV Mirror](https://www.kaggle.com/datasets/baderbotaiban/cic-iiot-2025-datasense-csv-mirror). 請遵守原始資料集與論文授權條款；本儲存庫不重新散布原始資料或原論文 PDF。

---

Academic course project · DataSense 2025 · Experimental results and reproducibility notes
