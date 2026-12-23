# TWLI CNN + CrackDect Toolkit

## 專案結構

```text
twli_cnn_pack/
├── main.py                     # 前處理、訓練、儲存模型
├── validate.py                 # 載入模型、測試、輸出 CrackDect 裂紋圖
├── twli_toolkit/
│   ├── __init__.py
│   ├── preprocess.py            # TWLI / Excel 前處理
│   ├── crackdect_adapter.py     # CrackDect API 與特徵轉換
│   ├── visualize.py             # 裂紋線疊圖、測試集聯絡表
│   ├── model.py                 # CNN 建立、訓練、驗證
│   └── optuna_search.py         # Optuna TPE 超參數搜尋
└── data/
    └── EPS05-1/
        ├── EPS05-1_CyclesToImg.xlsx
        └── SLB-15/
            ├── D7K_3195.JPG
            └── ...
```

## 安裝

在專案根目錄執行：

```bash
uv add keras tensorflow numpy pandas opencv-python openpyxl optuna matplotlib
uv add crackdect
```

CrackDect 0.2 的文件標示其原始測試環境為 Python 3.8，且使用部分較舊的 scikit-image API。若 Python 3.12 環境安裝後匯入失敗，需先處理 CrackDect 與 scikit-image 的相容性；這不影響其他 toolkit 模組的匯入，但前處理及裂紋視覺化都需要 CrackDect 可正常執行。

## 訓練

在專案根目錄執行：

```bash
uv run python main.py
```

訓練完成後會在根目錄產生 `twli_model.keras`。

當 `main.py` 使用 Optuna 搜尋模式時，最佳超參數會自動保存至 `outputs/optuna/best_params.json`，內容包含 `best_params`、最佳驗證 MAE、最佳 trial 編號及 trial 總數。後續可直接讀取此 JSON，無須重新執行搜尋。

請確認 `main.py` 與 `validate.py` 使用相同的 `ROI` 及 CrackDect 參數（`theta`、`crack_width`、`ar`、`bandwidth`、`n_stds`、`min_size`、`threshold`、`sensitivity`）。

## 單獨驗證已儲存的模型

```bash
uv run python validate.py --model-path twli_model.keras
```

可指定資料路徑與輸出位置：

```bash
uv run python validate.py --model-path twli_model.keras --image-dir data/EPS05-1/SLB-15 --label-path data/EPS05-1/EPS05-1_CyclesToImg.xlsx --output-dir outputs/validation
```

若要固定 ROI，格式為 `(x0, y0, x1, y1)`：

```bash
uv run python validate.py --model-path twli_model.keras --roi 100 80 1700 1500
```

## 驗證輸出

`outputs/validation/` 會包含：

- `crack_overlays/`：測試集每張圖片的 CrackDect 裂紋線疊圖，紅線為偵測到的裂紋線段。
- `crack_overlays/test_cracks_grid.png`：最多 12 張測試圖片的總覽圖，可用 `--max-grid-images` 調整。
- `test_predictions.csv`：測試影像、cycle、CrackDect 特徵、下一張影像的真實密度與模型預測密度。

注意：模型輸入是當前影像 `I_t` 與當前 CrackDect 特徵 `F_t`，標籤是下一筆影像的 CrackDect 密度 `rho_(t+1)`。因此疊圖顯示的是輸入影像 `I_t` 中的裂紋；CSV 的 true/pred next density 則對應下一筆影像。

CrackDect 輸出的端點在其 0.2 原始實作中依序以 `(row, column)` 表示；視覺化時已轉為 OpenCV 使用的 `(x, y)=(column, row)` 後畫線。
