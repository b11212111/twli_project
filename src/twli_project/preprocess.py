from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd


def preprocess_twli(
    image_dir: str | Path,
    label_path: str | Path,
    crack_feature_fn: Callable[[Path, np.ndarray], tuple],
    image_size: tuple[int, int] = (128, 128),
    roi: Optional[tuple[int, int, int, int]] = None,
    return_metadata: bool = False,
    cache_path: Optional[str | Path] = None,
    force_recompute: bool = False,
):
    """Read TWLI images and the Excel image/cycles mapping, with .npz caching support."""
    # ---------------- 1. 快取讀取機制 ----------------
    if cache_path is not None:
        cache_file = Path(cache_path)
        if cache_file.is_file() and not force_recompute:
            print(f"[Cache] 發現既有前處理快取，直接載入：{cache_file}")
            cached = np.load(cache_file, allow_pickle=True)
            images = cached["images"]
            features = cached["features"]
            cycles = cached["cycles"]
            image_paths = list(cached["image_paths"])

            result = (images[:-1], features[:-1], features[1:, 0:1], cycles[:-1])
            if not return_metadata:
                return result

            metadata = {
                "image_paths": image_paths[:-1],
                "cycles": cycles[:-1].copy(),
                "roi": roi,
            }
            return (*result, metadata)

    # ---------------- 2. 正常特徵計算流程 ----------------
    image_dir = Path(image_dir)
    label_path = Path(label_path)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"找不到圖片資料夾：{image_dir}")
    if not label_path.is_file():
        raise FileNotFoundError(f"找不到 Excel 標籤檔：{label_path}")

    df = pd.read_excel(label_path)
    required = {"image", "cycles"}
    if not required.issubset(df.columns):
        raise ValueError(f"Excel 必須包含欄位：{sorted(required)}")

    df = df.copy()
    df["image"] = df["image"].astype(str).str.strip().str.strip("'\"")
    df["cycles"] = pd.to_numeric(df["cycles"], errors="raise")
    df = df.sort_values("cycles").drop_duplicates("image").reset_index(drop=True)

    images, features, cycles, image_paths = [], [], [], []
    extensions = (".JPG", ".jpg", ".JPEG", ".jpeg", ".PNG", ".png", ".BMP", ".bmp")

    total_imgs = len(df)
    print(f"開始進行圖片特徵前處理，共 {total_imgs} 張圖片...")
    for idx, row in enumerate(df.itertuples(index=False)):
        stem = str(row.image)
        print(f"[{idx+1}/{total_imgs}] 正在處理圖片特徵: {stem} ...", flush=True, end="\r")

        path = next(
            (
                image_dir / f"{stem}{ext}"
                for ext in extensions
                if (image_dir / f"{stem}{ext}").is_file()
            ),
            None,
        )
        if path is None:
            raise FileNotFoundError(f"Excel 中的圖片找不到：{stem}")

        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"OpenCV 無法讀取圖片：{path}")

        roi_gray = gray
        if roi is not None:
            x0, y0, x1, y1 = roi
            if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
                raise ValueError(
                    f"ROI {roi} 超出圖片 {path} 範圍，圖片尺寸為 (W,H)="
                    f"({gray.shape[1]},{gray.shape[0]})"
                )
            roi_gray = gray[y0:y1, x0:x1]

        feature = np.asarray(
            crack_feature_fn(path, roi_gray), dtype=np.float32
        ).reshape(-1)
        if feature.shape != (3,):
            raise ValueError(
                "crack_feature_fn 必須回傳三個值："
                "(density, count, mean_length)。"
            )
        if not np.all(np.isfinite(feature)):
            raise ValueError(f"CrackDect 特徵包含非有限數值：{path}")

        h, w = image_size
        resized = cv2.resize(roi_gray, (w, h), interpolation=cv2.INTER_AREA)
        resized = resized.astype(np.float32) / 255.0

        images.append(resized[..., np.newaxis])
        features.append(feature)
        cycles.append(float(row.cycles))
        image_paths.append(str(path.resolve()))

    print()  # 換行清空 \r 的進度顯示

    if len(images) < 2:
        raise ValueError("至少需要兩張對應的圖片，才能建立下一張圖片的標籤。")

    images = np.asarray(images, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)
    cycles = np.asarray(cycles, dtype=np.float32).reshape(-1, 1)

    # ---------------- 3. 儲存快取機制 ----------------
    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_file,
            images=images,
            features=features,
            cycles=cycles,
            image_paths=np.asarray(image_paths),
        )
        print(f"[Cache] 前處理結果已快取至：{cache_file.resolve()}")

    # X_t = [I_t, F_t], y_t = crack_density_(t+1)
    result = (images[:-1], features[:-1], features[1:, 0:1], cycles[:-1])

    if not return_metadata:
        return result

    metadata = {
        "image_paths": image_paths[:-1],
        "cycles": cycles[:-1].copy(),
        "roi": roi,
    }
    return (*result, metadata)