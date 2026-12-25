from pathlib import Path
import cv2
import numpy as np


def detect_cracks_single(
    image: np.ndarray,
    *,
    theta: float = 90,
    theta_offsets: tuple = (-7, 0, 7),  # 裂紋上下傾斜約 ±7°，分三個角度偵測
    crack_width: int = 3,
    ar: float = 3.0,
    bandwidth: float = 1.2,
    n_stds: float = 3,
    min_size: int = 20,
    threshold: str = "yen",
    sensitivity: float = 10,            # 越大抓越多；建議範圍 5~12
    background_sigma: float = 6,        # 扣除紗束、編織格的明暗背景
    fixed_threshold: float | None = None,  # 所有影像共用的門檻；設定後忽略 threshold / sensitivity
):
    """回傳 (裂紋密度 [1/px], 線段 (N,2,2) [row, col], 各角度平均前景比例)。"""
    if image is None or np.asarray(image).ndim != 2:
        raise ValueError("CrackDect 輸入必須是 2D 灰階圖片。")

    from crackdect import crack_detection

    if fixed_threshold is not None:
        crack_detection._THRESHOLDS["fixed"] = lambda response: fixed_threshold
        threshold, sensitivity = "fixed", 0

    img = np.asarray(image, dtype=np.float32)
    highpass = img - cv2.GaussianBlur(img, (0, 0), background_sigma)

    segments, foreground = [], []
    for offset in theta_offsets:
        _, cracks, rho_th = crack_detection.detect_cracks(
            [highpass], theta=theta + offset, crack_width=crack_width, ar=ar,
            bandwidth=bandwidth, n_stds=n_stds, min_size=min_size,
            threshold=threshold, sensitivity=sensitivity,
        )
        segments.append(np.asarray(cracks[0], dtype=np.float32).reshape(-1, 2, 2))
        foreground.append(rho_th[0])

    segments = np.concatenate(segments)
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)

    # 合併不同角度重複抓到的裂紋：長者優先，重疊超過一半就丟棄
    used = np.zeros(img.shape, dtype=np.uint8)
    limit = np.array(img.shape) - 1
    kept = []
    for i in np.argsort(-lengths):
        p0, p1 = segments[i]
        steps = np.linspace(0, 1, int(lengths[i]) + 1)[:, None]
        pts = np.clip(np.round(p0 + (p1 - p0) * steps), 0, limit).astype(int)
        if used[pts[:, 0], pts[:, 1]].mean() < 0.5:
            kept.append(i)
            cv2.line(used, (int(pts[0, 1]), int(pts[0, 0])),
                     (int(pts[-1, 1]), int(pts[-1, 0])), 1, 7)

    cracks = segments[kept]
    density = float(lengths[kept].sum()) / img.size
    return density, cracks, float(np.mean(foreground))


def extract_crack_features(image_path: Path, roi_gray: np.ndarray, **crackdect_parameters):
    del image_path
    density, cracks, _ = detect_cracks_single(roi_gray, **crackdect_parameters)
    mean_length = 0.0
    if len(cracks):
        mean_length = float(np.mean(np.linalg.norm(cracks[:, 1] - cracks[:, 0], axis=1)))
    return density, float(len(cracks)), mean_length