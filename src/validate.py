import argparse
import csv
from functools import partial
from pathlib import Path

import numpy as np

from twli_project import (
    preprocess_twli,
    validate_model,
    extract_crack_features,
    save_crack_overlays,
    plot_parity_heatmap
)

from crackdect_config import CRACKDECT_PARAMETERS

CACHE_PATH = Path("src/data/twli_preprocessed.npz")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Load a saved CNN model, evaluate the chronological test split, "
                    "and save CrackDect crack overlays for test images."
    )
    parser.add_argument(
        "--model-path", 
        type=Path, 
        default=Path("src/twli_model.keras"),
        help="已訓練的 Keras 模型，預設為 src/twli_model.keras"
    )
    parser.add_argument("--image-dir", type=Path,
                        default=Path("src/data/EPS05-1/SLB-15"))
    parser.add_argument("--label-path", type=Path,
                        default=Path("src/data/EPS05-1_CyclesToImg.xlsx"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/validation"))
    parser.add_argument(
        "--roi", 
        type=int, 
        nargs=4, 
        default=[800, 850, 2460, 4100],
        metavar=("X0", "Y0", "X1", "Y1"),
        help="固定 ROI; 格式為 x0 y0 x1 y1"
    )
    parser.add_argument("--max-grid-images", type=int, default=12,
                        help="聯絡表最多顯示幾張測試影像；個別 overlay 仍會全部儲存")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser


def chronological_test_slice(n, train_ratio=0.70, val_ratio=0.15):
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError("樣本數不足，無法依照指定比例切分 train/validation/test。")
    return val_end, n


def run_validation(
    model_path: str | Path,
    image_dir: str | Path,
    label_path: str | Path,
    output_dir: str | Path,
    cached_data_path: str | Path = None,
    *,
    roi=None,
    crackdect_parameters=None,
    batch_size=16,
    max_grid_images=12,
):
    model_path = Path(model_path)
    image_dir = Path(image_dir)
    parameters = crackdect_parameters or {}
    feature_fn = partial(extract_crack_features, **parameters)

    data = preprocess_twli(
        image_dir=image_dir,
        label_path=label_path,
        crack_feature_fn=feature_fn,
        image_size=(128, 128),
        roi=roi,
        cache_path=cached_data_path,
        return_metadata=True,
    )
    image_array, crack_array, label_array, cycles_array, metadata = data

    start, end = chronological_test_slice(len(label_array))
    test_data = (
        image_array[start:end],
        crack_array[start:end],
        label_array[start:end],
    )

    # =====【核心修改處】：將檔名與 image_dir 自動拼接為完整路徑 =====
    raw_test_paths = metadata["image_paths"][start:end]
    test_paths = [
        (image_dir / Path(p).name) if not Path(p).is_file() else Path(p)
        for p in raw_test_paths
    ]
    # ==============================================================

    test_cycles = metadata["cycles"][start:end]

    metrics, predictions = validate_model(
        model_path,
        test_data,
        batch_size=batch_size,
        return_predictions=True,
    )
    y_true = test_data[2]

    # 基準線：直接用「目前密度」當「下一張密度」，模型至少要贏過它
    # crack_array[:, 0] 與標籤同為 密度 x density_scale
    metrics["baseline_mae"] = float(np.mean(np.abs(test_data[1][:, 0] - y_true[:, 0])))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = save_crack_overlays(
        test_paths,
        output_dir / "crack_overlays",
        roi=roi,
        crackdect_parameters=parameters,
        cycles=test_cycles,
        y_true=y_true,
        y_pred=predictions,
        max_grid_images=max_grid_images,
    )

    csv_path = output_dir / "test_predictions.csv"
    fieldnames = [
        "image_path",
        "overlay_path",
        "cycles",
        "crack_density",
        "crack_count",
        "threshold_density",
        "true_next_density",
        "pred_next_density",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\nTest metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6g}")
    print(f"\nCrack overlays: {output_dir / 'crack_overlays'}")
    print(f"Contact sheet: {output_dir / 'crack_overlays' / 'test_cracks_grid.png'}")
    print(f"Prediction CSV: {csv_path}")

    heatmap_path = output_dir / "parity_heatmap.png"
    plot_parity_heatmap(y_true, predictions, heatmap_path, tolerance=0.05)
    print(f"Parity Heatmap: {heatmap_path}")

    return metrics, predictions, records


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_validation(
        model_path=args.model_path,
        image_dir=args.image_dir,
        label_path=args.label_path,
        output_dir=args.output_dir,
        cached_data_path=CACHE_PATH,
        roi=tuple(args.roi) if args.roi is not None else None,
        crackdect_parameters=CRACKDECT_PARAMETERS,
        batch_size=args.batch_size,
        max_grid_images=args.max_grid_images,
    )


if __name__ == "__main__":
    main()