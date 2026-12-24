# TWLI CNN + CrackDect Toolkit

基於熱波影像（TWLI）與 CrackDect
裂紋特徵萃取的疲勞裂紋密度預測神經網路系統。

本專案使用雙分支 CNN 結合 TWLI 影像資訊與 CrackDect
萃取的裂紋特徵，進行疲勞裂紋密度預測，並提供模型訓練、Optuna
超參數搜尋、模型驗證與裂紋可視化功能。

------------------------------------------------------------------------

## 專案結構

``` text
twli_project/
├── pyproject.toml               # 專案相依性、套件資訊與 CLI 指令註冊
├── uv.lock                      # 依賴版本精確鎖定檔
├── README.md                    # 專案說明文件
├── src/
│   ├── main.py                  # 訓練與 Optuna 超參數搜尋入口
│   ├── validate.py              # 模型驗證、測試集評估與裂紋可視化
│   ├── crackdect/               # 內嵌修復版 CrackDect 0.2
│   │   ├── __init__.py
│   │   ├── crack_detection.py
│   │   └── ...
│   ├── twli_project/            # 核心套件模組
│   │   ├── __init__.py
│   │   ├── preprocess.py         # TWLI 影像／Excel 前處理與 .npz 快取機制
│   │   ├── crackdect_adapter.py  # 特徵萃取與介面適配層
│   │   ├── visualize.py          # 裂紋線疊圖、測試集聯絡表繪製
│   │   ├── model.py              # 雙分支 CNN 建立、訓練與評估
│   │   └── optuna_search.py      # Optuna TPE 貝式超參數最佳化
│   └── data/                     # 疲勞試驗資料與前處理快取
│       ├── EPS05-1_CyclesToImg.xlsx
│       ├── twli_preprocessed.npz # 自動生成的特徵快取檔
│       └── EPS05-1/
│           └── SLB-15/
│               ├── D7K_3195.JPG
│               └── ...
└── outputs/
    ├── optuna/                  # Optuna 搜尋結果（best_params.json）
    └── validation/              # 驗證成果（crack_overlays/、test_predictions.csv）
```

------------------------------------------------------------------------

## 環境需求

-   Python 3.12
-   NumPy 2.x
-   scikit-image \>= 0.25
-   其餘 Python 套件依 `pyproject.toml` 與 `uv.lock` 安裝

> 專案已將 `crackdect 0.2` 內嵌於 `src/`，並修復原始套件在 Python
> 3.12、NumPy 2.x 與 scikit-image \>= 0.25 環境下的棄用 API，以及 Numba
> JIT 編譯相容性問題。一般情況下不需要另外安裝 CrackDect。

------------------------------------------------------------------------

## 快速安裝

請先切換至專案根目錄。

### 方式 A：使用 uv（推薦）

``` bash
uv sync
```

### 方式 B：使用一般 pip

若尚未安裝 `uv`，也可以使用 Python 虛擬環境與 `pip`：

``` bash
python -m venv .venv
```

Windows PowerShell：

``` powershell
.venv\\Scripts\\Activate.ps1
```

Windows CMD：

``` bat
.venv\\Scripts\\activate.bat
```

Linux / macOS：

``` bash
source .venv/bin/activate
```

安裝專案與相依套件：

``` bash
pip install -e .
```

------------------------------------------------------------------------

## 特徵快取機制

為避免每次執行訓練或驗證時，都重新進行 CrackDect
裂紋追蹤與形態學計算，專案提供前處理特徵快取機制。

-   **首次執行：** 程式會逐張處理影像，執行 CrackDect
    裂紋追蹤與形態學計算，並將萃取出的特徵與影像矩陣壓縮儲存至
    `src/data/twli_preprocessed.npz`。
-   **後續執行：** 程式會直接載入快取特徵（通常僅需約 0.1
    秒），避免重複影像前處理。
-   **重新計算快取：** 若新增／更換圖片，或調整 ROI 設定，可在 `main.py`
    中將 `FORCE_RECOMPUTE = True`，強制重新計算並覆蓋快取。

> 請確認快取檔案與目前使用的影像資料及 ROI
> 設定相符；資料或前處理設定變更後，應重新計算快取。

------------------------------------------------------------------------

## 模型訓練與超參數搜尋

### 1. 執行訓練

在專案根目錄執行：

``` bash
uv run src/main.py
```

若使用一般 pip 環境：

``` bash
python src/main.py
```

### 2. 選擇執行模式

可在 `src/main.py` 中設定 `mode`：

``` python
mode = "train"
```

-   `mode = "train"`：直接執行模型訓練。
-   `mode = "optuna"`：執行 Optuna 超參數搜尋。

### 3. Optuna 搜尋結果

在 Optuna 模式下，程式會自動搜尋較佳超參數，並將最佳參數儲存至：

``` text
outputs/optuna/best_params.json
```

後續可重複參考此檔案中的最佳參數。

### 4. 模型輸出

訓練完成後，模型會輸出至：

``` text
src/twli_model.keras
```

------------------------------------------------------------------------

## 模型驗證與裂紋可視化

### 1. 快速執行驗證

專案已註冊 CLI 指令，可直接執行：

``` bash
uv run twli-validate
```

也可以透過完整腳本執行：

``` bash
uv run src/validate.py --model-path src/twli_model.keras
```

### 2. 自訂驗證參數

若要指定不同測試集資料夾、Excel 標籤或輸出目錄，可使用以下參數：

``` bash
uv run src/validate.py \
    --model-path src/twli_model.keras \
    --image-dir src/data/EPS05-1/SLB-15 \
    --label-path src/data/EPS05-1_CyclesToImg.xlsx \
    --output-dir outputs/validation
```

### 3. 驗證輸出

驗證結果預設儲存於：

``` text
outputs/validation/
```

其中包含模型預測結果與裂紋可視化輸出，例如：

-   `test_predictions.csv`：測試集預測結果。
-   `crack_overlays/`：裂紋線疊圖。
-   其他由驗證流程產生的圖表或檔案。

------------------------------------------------------------------------

## 常用指令整理

  ------------------------------------------------------------------------------------------------
  用途                                指令
  ----------------------------------- ------------------------------------------------------------
  安裝相依套件                        `uv sync`

  執行模型訓練／搜尋入口              `uv run src/main.py`

  一般 Python 環境執行                `python src/main.py`

  快速模型驗證                        `uv run twli-validate`

  指定模型路徑驗證                    `uv run src/validate.py --model-path src/twli_model.keras`
  ------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 注意事項

1.  所有指令預設皆在專案根目錄執行。
2.  請確認 `src/data/` 中的影像資料與 Excel 標籤檔路徑正確。
3.  首次執行前處理時會建立 `twli_preprocessed.npz`
    快取，所需時間可能較長；後續執行會優先讀取快取。
4.  若影像資料或 ROI 設定有變更，請設定 `FORCE_RECOMPUTE = True`
    重新產生快取。
5.  驗證時請確認 `--model-path` 指向已完成訓練的 `.keras` 模型檔。
6.  `outputs/` 內的搜尋結果與驗證輸出會依實際執行流程產生。

------------------------------------------------------------------------

## License

請依專案實際採用的授權條款補上 License 資訊。
