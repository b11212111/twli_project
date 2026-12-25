from functools import partial
from pathlib import Path
import json
import argparse

import numpy as np
import keras

from twli_project import (
    preprocess_twli,
    build_model,
    train_model,
    validate_model,
    bayes_search,
    extract_crack_features,
)

from validate import main as validate_main
from crackdect_config import CRACKDECT_PARAMETERS

IMAGE_DIR = Path("src/data/EPS05-1/SLB-15")
LABEL_PATH = Path("src/data/EPS05-1_CyclesToImg.xlsx")
MODEL_PATH = Path("src/twli_model.keras")
OPTUNA_OUTPUT_DIR = Path("./outputs/optuna")
BEST_PARAMS_PATH = OPTUNA_OUTPUT_DIR / "best_params.json"
ROI = (800, 850, 2460, 4100)  # set (x0, y0, x1, y1) when a fixed ROI has been selected

# ===== 新增：快取檔案設定 =====
CACHE_PATH = Path("src/data/twli_preprocessed.npz")

def build_parser():
    parser = argparse.ArgumentParser(
        description="Set parameters for CrackDect and TWLI model training/validation."
    )
    parser.add_argument(
        "--mode", choices=("train", "optuna", "validate"), default="optuna",
        type=str, help="選擇 'train' 或 'optuna' 或 'validate' 模式；預設為 'optuna'"
    )
    parser.add_argument(
        "--update", action=argparse.BooleanOptionalAction, default=False,
        help="是否在訓練前重新計算 CrackDect 特徵；預設為 False"
    )
    parser.add_argument(
        "--validate", action=argparse.BooleanOptionalAction, default=False,
        help="是否在訓練後進行驗證；預設為 False"
    )
    return parser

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
    args = build_parser().parse_args()

    feature_fn = partial(extract_crack_features, **CRACKDECT_PARAMETERS)
    
    # 傳入 cache_path 與 force_recompute
    data = preprocess_twli(
        image_dir=IMAGE_DIR,
        label_path=LABEL_PATH,
        crack_feature_fn=feature_fn,
        image_size=(128, 128),
        roi=ROI,
        cache_path=CACHE_PATH,
        force_recompute=args.update,
    )

    train_data, val_data, test_data = chronological_split(data)
    print("val baseline MAE:", np.mean(np.abs(val_data[1][:, 0] - val_data[2][:, 0])))
    mode = args.mode  # choose "train" or "optuna"
    if mode != "optuna":
        keras.utils.set_random_seed(42)

    if mode == "optuna":
        study = bayes_search(
            train_data=train_data,
            validation_data=val_data,
            image_shape=train_data[0].shape[1:],
            n_trials=40,
        )
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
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
            weight_decay=params["weight_decay"],
        )
        batch_size = params["batch_size"]
    elif mode == "train":
        model = build_model(
            image_shape=train_data[0].shape[1:],
            crack_features=train_data[1].shape[1],
        )
        batch_size = 16
    elif mode == "validate":
        validate_main([])  # 直接呼叫 validate.py 的 main()，不進行訓練
        return
    else:
        raise ValueError("Invalid mode. Choose 'train' or 'optuna' or 'validate'.")

    # 兩種模式都要訓練後才儲存
    train_model(
        model,
        train_data,
        validation_data=val_data,
        epochs=100,  # 與 bayes_search 的 max_epochs 一致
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

    if args.validate:
        validate_main([])

if __name__ == "__main__":
    main()