# TWLI CNN + CrackDect

以透射白光影像（Transilluminated White Light Imaging, TWLI）分析複合材料疲勞裂紋：用 CrackDect 量測裂紋密度，再以 CNN 預測下一張影像的裂紋密度。

本專案為課程實作。裂紋偵測依據 CrackDect 論文的方法並加以調整，CNN 預測是額外的延伸。

## 快速開始

需要 Python 3.12 與 [uv](https://docs.astral.sh/uv/)。所有指令都在專案根目錄執行。

```bash
git clone https://github.com/b11212111/twli_project.git
cd twli_project
uv sync
uv run python src/main.py --mode validate
```

這會載入 repo 內的快取與模型，不重新訓練。結果輸出到 `outputs/validation/`：

- `test_predictions.csv`：43 筆測試結果
- `crack_overlays/`：裂紋疊圖與總覽圖
- `parity_heatmap.png`：預測值對真值（顏色代表點的密集程度）

> Windows 上請把專案放在**不含中文的路徑**，否則 OpenCV 可能讀不到圖片。

### 不使用 uv

```bash
python3.12 -m venv .venv      # Windows PowerShell: py -3.12 -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install https://github.com/b11212111/twli_project/archive/refs/heads/main.zip
python -m pip install -e .
python src/main.py --mode validate
```

這個方式不會依照 `uv.lock` 鎖定版本。

## 資料

資料來源：[Zenodo record 1146146](https://zenodo.org/records/1146146)，本專案使用試件 EPS05-1。

repo 只附測試集的 43 張影像（`D7K_3433`～`D7K_3475`）。快取 `src/data/twli_preprocessed.npz` 包含全部 282 張的特徵與縮圖，所以驗證和訓練不需要其他原圖；重新計算快取才需要。

## 方法

1. 裁切固定 ROI `(800, 850, 2460, 4100)`。
2. 高斯濾波扣除紗束與編織格的明暗背景。
3. 用 CrackDect 在 83°、90°、97° 三個角度偵測，再合併重複的線段。
4. 所有影像使用同一個固定門檻（-1.4），避免密度隨影像忽高忽低。
5. CNN 輸入 128×128 影像與 3 個裂紋特徵（密度、數量、平均長度），預測**密度變化量**，加上目前密度即為下一張的預測值。

第 2～4 步是本專案加入的調整，不是 CrackDect 原方法。參數在 `src/crackdect_config.py`。

資料依時間順序切分：訓練 196、驗證 42、測試 43 筆。

## 結果

密度單位為 ×1000 /px。

| 測試集 | MAE | R² |
|---|---|---|
| CNN | 0.095 | 0.57 |
| 直接用目前密度（persistence） | 0.096 | 0.55 |
| 目前和前 4 張的中位數 | 0.086 | 0.63 |

CNN 只略優於 persistence，且不如移動中位數。在目前的偵測精度下，影像對下一步密度提供的額外資訊很有限。

### 限制

- 只使用單一試件。
- 沒有人工標註，標籤來自 CrackDect 的偵測結果，偵測誤差也包含在內。
- 開發過程中參考過測試結果來調整偵測方法與模型，測試分數可能偏樂觀。

## 訓練

訓練會**覆蓋** `src/twli_model.keras`。

```bash
uv run python src/main.py --validate      # Optuna 40 trials，再訓練並驗證
uv run python src/main.py --mode train    # 用預設超參數訓練
```

Optuna 的最佳參數存在 `outputs/optuna/best_params.json`。

## 快取

ROI、縮放比例、CrackDect 參數或 `crackdect_adapter.py` 改變時，快取會自動重算。更換影像或 Excel，或修改 `src/crackdect/` 時，需手動指定：

```bash
uv run python src/main.py --mode validate --update
```

重新計算需要先下載完整影像，放到 `src/data/EPS05-1/SLB-15/`。

## 專案結構

```text
src/
├── main.py               # 訓練、超參數搜尋入口
├── validate.py           # 測試集評估與視覺化
├── crackdect_config.py   # 偵測參數
├── crackdect/            # 內嵌並修復相容性的 CrackDect 0.2
├── twli_project/         # 前處理、偵測介面、模型、Optuna、繪圖
├── twli_model.keras      # 訓練好的模型
└── data/                 # Excel、快取、影像
```