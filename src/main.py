import os
os.environ["NUMBA_DISABLE_JIT"] = "1"

from functools import partial
from pathlib import Path
import json

import keras

from twli_project import (
    preprocess_twli,
    build_model,
    train_model,
    validate_model,
    bayes_search,
    extract_crack_features,
)

IMAGE_DIR = Path("src/data/EPS05-1/SLB-15")
LABEL_PATH = Path("src/data/EPS05-1_CyclesToImg.xlsx")
MODEL_PATH = Path("src/twli_model.keras")
OPTUNA_OUTPUT_DIR = Path("./outputs/optuna")
BEST_PARAMS_PATH = OPTUNA_OUTPUT_DIR / "best_params.json"
ROI = (800, 850, 2460, 4100)  # set (x0, y0, x1, y1) when a fixed ROI has been selected

# ===== 新增：快取檔案設定 =====
CACHE_PATH = Path("src/data/twli_preprocessed.npz")
FORCE_RECOMPUTE = False  # 設為 True 時會忽略舊快取、強制重新執行 CrackDect

# These parameters must be kept the same in main.py and validate.py.
CRACKDECT_PARAMETERS = {
    "theta": 90,           # 改為 90 度（抓橫向受拉裂紋；若紋路是斜向可微調）
    "crack_width": 3,      # 改細一點（原本 10 太粗，改為 3~5 像素）
    "ar": 2,
    "bandwidth": 1,
    "n_stds": 1.5,         # 調低門檻（原本 3 太嚴格，改 1.5 讓細微裂紋顯現）
    "min_size": 10,        # 最小長度過濾掉零碎噪聲點
    "threshold": "yen",
    "sensitivity": 0,
}


def chronological_split(data, train_ratio=0.70, val_ratio=0.15):
    """Chronological train/validation/test split."""
    image_array, crack_array, label_array, cycles_array = data
    n = len(label_array)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError("樣本數不足，無法依照指定比例切分 train/validation/test。")

    def part(start, end):
        return (
            image_array[start:end],
            crack_array[start:end],
            label_array[start:end],
        )

    return part(0, train_end), part(train_end, val_end), part(val_end, n)


def main():
    feature_fn = partial(extract_crack_features, **CRACKDECT_PARAMETERS)
    
    # 傳入 cache_path 與 force_recompute
    data = preprocess_twli(
        image_dir=IMAGE_DIR,
        label_path=LABEL_PATH,
        crack_feature_fn=feature_fn,
        image_size=(128, 128),
        roi=ROI,
        cache_path=CACHE_PATH,
        force_recompute=FORCE_RECOMPUTE,
    )

    train_data, val_data, test_data = chronological_split(data)
    mode = "optuna"  # choose "train" or "optuna"

    if mode == "optuna":
        study = bayes_search(
            train_data=train_data,
            validation_data=val_data,
            image_shape=train_data[0].shape[1:],
            n_trials=20,
        )
        OPTUNA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        best_result = {
            "best_params": study.best_params,
            "best_validation_mae": float(study.best_value),
            "best_trial_number": int(study.best_trial.number),
            "n_trials": int(len(study.trials)),
        }
        BEST_PARAMS_PATH.write_text(
            json.dumps(best_result, ensure_ascii=False, indent=4),
            encoding="utf-8",
        )
        print("Best parameters:", study.best_params)
        print("Saved best parameters:", BEST_PARAMS_PATH)
        params = study.best_params
        model = build_model(
            image_shape=train_data[0].shape[1:],
            crack_features=train_data[1].shape[1],
            learning_rate=params["learning_rate"],
            dense_units=params["dense_units"],
            dropout_rate=params["dropout_rate"],
        )
        batch_size = params["batch_size"]
    else:
        model = build_model(
            image_shape=train_data[0].shape[1:],
            crack_features=train_data[1].shape[1],
        )
        batch_size = 16

        train_model(
            model,
            train_data,
            validation_data=val_data,
            epochs=50,
            batch_size=batch_size,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=8, restore_best_weights=True
                )
            ],
            verbose=1
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print("Saved model:", MODEL_PATH)
    print("Test metrics:", validate_model(MODEL_PATH, test_data, batch_size=batch_size))


if __name__ == "__main__":
    main()