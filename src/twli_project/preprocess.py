import hashlib
import inspect
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional
import warnings

import cv2
import numpy as np
import pandas as pd


def _worker_process_single(args):
    """單張圖片的獨立工作行程（支援多核心平行運算）"""
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="skimage")
    # 限制每個 worker 內部的 OpenCV 單線程，避免多核心競爭反而變慢
    cv2.setNumThreads(1)

    path, stem, cycle, roi, crack_feature_fn, image_size, density_scale = args

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"OpenCV 無法讀取圖片：{path}")

    roi_gray = gray
    if roi is not None:
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
            raise ValueError(f"ROI {roi} 超出圖片 {path} 範圍")
        roi_gray = gray[y0:y1, x0:x1]

    raw_feature = np.asarray(crack_feature_fn(path, roi_gray), dtype=np.float32).reshape(-1)
    if raw_feature.shape != (3,) or not np.all(np.isfinite(raw_feature)):
        raise ValueError(f"CrackDect 特徵異常：{path}")

    # 特徵尺度平衡
    feature = raw_feature.copy()
    feature[0] = feature[0] * density_scale
    feature[1] = feature[1] / 100.0
    feature[2] = feature[2] / 50.0

    # CNN 輸入縮圖
    h, w = image_size
    resized = cv2.resize(roi_gray, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    return (
        resized[..., np.newaxis],
        feature,
        float(cycle),
        path.name,
    )


def _feature_signature(feature_fn) -> str:
    """特徵函式的參數與原始檔內容；任一改變，快取就失效。"""
    func = getattr(feature_fn, "func", feature_fn)
    params = getattr(feature_fn, "keywords", {})
    # 統一換行字元，讓 WSL 和 Windows 算出相同結果
    source = Path(inspect.getsourcefile(func)).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(repr(sorted(params.items())).encode() + source).hexdigest()


def preprocess_twli(
    image_dir: str | Path,
    label_path: str | Path,
    crack_feature_fn: Callable[[Path, np.ndarray], tuple],
    image_size: tuple[int, int] = (128, 128),
    roi: Optional[tuple[int, int, int, int]] = None,
    density_scale: float = 1000.0,
    return_metadata: bool = False,
    cache_path: Optional[str | Path] = None,
    force_recompute: bool = False,
    num_workers: Optional[int] = None,
):
    """Read TWLI images with high-speed Multiprocessing and .npz caching."""
    # ---------------- 1. 快取讀取與智慧校驗機制 ----------------
    signature = _feature_signature(crack_feature_fn)
    if cache_path is not None:
        cache_file = Path(cache_path)
        if cache_file.is_file() and not force_recompute:
            cached = np.load(cache_file, allow_pickle=True)
            cached_roi = tuple(cached["roi"]) if "roi" in cached and cached["roi"].size == 4 else None
            cached_scale = float(cached["density_scale"]) if "density_scale" in cached else 1.0

            cached_signature = str(cached["signature"]) if "signature" in cached else ""

            if (cached_roi == roi and np.isclose(cached_scale, density_scale)
                    and cached_signature == signature):
                print(f"[Cache] 載入既有快取：{cache_file} (ROI: {roi}, Scale: {density_scale})")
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
                    "density_scale": density_scale,
                }
                return (*result, metadata)
            else:
                print(f"[Cache] ROI、尺度或 CrackDect 設定已變更，自動重新計算...")

    # ---------------- 2. 正常特徵計算（多核心平行） ----------------
    image_dir = Path(image_dir)
    label_path = Path(label_path)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"找不到圖片資料夾：{image_dir}")
    if not label_path.is_file():
        raise FileNotFoundError(f"找不到 Excel 標籤檔：{label_path}")

    df = pd.read_excel(label_path)
    df["image"] = df["image"].astype(str).str.strip().str.strip("'\"")
    df["cycles"] = pd.to_numeric(df["cycles"], errors="raise")
    df = df.sort_values("cycles").drop_duplicates("image").reset_index(drop=True)

    # 建立記憶體檔案索引字典，省去每次迴圈讀硬碟
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    disk_files = {p.stem: p for p in image_dir.iterdir() if p.suffix.lower() in valid_exts}

    tasks = []
    for row in df.itertuples(index=False):
        stem = str(row.image)
        if stem not in disk_files:
            raise FileNotFoundError(f"Excel 中的圖片找不到：{stem}")
        path = disk_files[stem]
        tasks.append((path, stem, row.cycles, roi, crack_feature_fn, image_size, density_scale))

    total_imgs = len(tasks)
    workers = num_workers or max(1, (os.cpu_count() or 4) - 1)
    print(f"啟動多核心平行前處理，共 {total_imgs} 張圖片，使用 {workers} 個 CPU 行程加速...")

    images, features, cycles, image_paths = [], [], [], []

    # 使用 ProcessPoolExecutor 平行化處理，保持原有輸入順序
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for idx, res in enumerate(executor.map(_worker_process_single, tasks)):
            img, feat, cyc, p_name = res
            images.append(img)
            features.append(feat)
            cycles.append(cyc)
            image_paths.append(p_name)
            print(f"[{idx+1}/{total_imgs}] 完成: {p_name}", flush=True, end="\r")

    print(f"\n前處理全部完成！共處理 {total_imgs} 張圖片。")

    if len(images) < 2:
        raise ValueError("至少需要兩張對應的圖片才能建立訓練標籤。")

    images = np.asarray(images, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)
    cycles = np.asarray(cycles, dtype=np.float32).reshape(-1, 1)

    # ---------------- 3. 儲存快取 ----------------
    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        roi_to_save = np.asarray(roi if roi is not None else [], dtype=np.int32)
        np.savez_compressed(
            cache_file,
            images=images,
            features=features,
            cycles=cycles,
            image_paths=np.asarray(image_paths),
            roi=roi_to_save,
            density_scale=np.float32(density_scale),
            signature=signature,
        )
        print(f"[Cache] 前處理結果已快取至：{cache_file.resolve()}")

    result = (images[:-1], features[:-1], features[1:, 0:1], cycles[:-1])
    if not return_metadata:
        return result

    metadata = {
        "image_paths": image_paths[:-1],
        "cycles": cycles[:-1].copy(),
        "roi": roi,
        "density_scale": density_scale,
    }
    return (*result, metadata)