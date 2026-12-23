from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd


def preprocess_twli(
    image_dir: str,
    label_path: str,
    crack_feature_fn: Callable[[Path, np.ndarray], tuple],
    image_size: tuple[int, int] = (128, 128),
    roi: Optional[tuple[int, int, int, int]] = None,
    return_metadata: bool = False,
):
    """Read TWLI images and the Excel image/cycles mapping.

    ``crack_feature_fn(image_path, roi_gray_original)`` must return:
        ``(crack_density, crack_count, mean_crack_length)``.

    The crack detector receives the original-resolution ROI. The CNN receives a
    separately resized, normalized copy of that ROI.

    Returns the original four arrays by default. With ``return_metadata=True``,
    a fifth dictionary is appended; its image_paths and cycles correspond to
    the current-frame inputs (the final image is the next-frame target only).
    """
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

    for row in df.itertuples(index=False):
        stem = str(row.image)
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

    if len(images) < 2:
        raise ValueError("至少需要兩張對應的圖片，才能建立下一張圖片的標籤。")

    images = np.asarray(images, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)
    cycles = np.asarray(cycles, dtype=np.float32).reshape(-1, 1)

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
