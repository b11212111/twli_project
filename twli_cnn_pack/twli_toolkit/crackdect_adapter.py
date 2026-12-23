from pathlib import Path

import numpy as np


def detect_cracks_single(
    image: np.ndarray,
    *,
    theta: float = 0,
    crack_width: int = 10,
    ar: float = 2,
    bandwidth: float = 1,
    n_stds: int = 3,
    min_size: int = 5,
    threshold: str = "yen",
    sensitivity: float = 0,
):
    """Run the official CrackDect ``detect_cracks`` function on one grayscale image.

    CrackDect's function accepts a list/stack, so the single image is wrapped in
    a one-element list. CrackDect 0.2 returns three lists; this adapter unwraps
    their first entries.
    """
    if image is None or np.asarray(image).ndim != 2:
        raise ValueError("CrackDect 輸入必須是 2D 灰階圖片。")
    if crack_width <= 0:
        raise ValueError("crack_width 必須大於 0。")

    # Import lazily: the rest of the toolkit can still be imported before
    # CrackDect and its dependencies are installed.
    try:
        from crackdect.crack_detection import detect_cracks
    except ImportError as exc:
        raise ImportError(
            "無法匯入 CrackDect。請確認目前 uv 環境已安裝 crackdect，"
            "且其 scikit-image 等相依套件相容。"
        ) from exc

    rho_list, cracks_list, rho_th_list = detect_cracks(
        [np.asarray(image)],
        theta=theta,
        crack_width=crack_width,
        ar=ar,
        bandwidth=bandwidth,
        n_stds=n_stds,
        min_size=min_size,
        threshold=threshold,
        sensitivity=sensitivity,
    )

    cracks = np.asarray(cracks_list[0], dtype=np.float32)
    if cracks.size == 0:
        cracks = np.empty((0, 2, 2), dtype=np.float32)
    else:
        cracks = cracks.reshape(-1, 2, 2)

    return float(rho_list[0]), cracks, float(rho_th_list[0])


def extract_crack_features(
    image_path: Path,
    roi_gray: np.ndarray,
    **crackdect_parameters,
):
    """Return (crack density, crack count, mean crack length) for preprocessing."""
    del image_path  # the detector operates on the supplied original-resolution ROI
    density, cracks, _ = detect_cracks_single(roi_gray, **crackdect_parameters)

    if len(cracks) == 0:
        mean_length = 0.0
    else:
        # The CrackDect 0.2 implementation builds coordinates as (row, column).
        lengths = np.linalg.norm(cracks[:, 1, :] - cracks[:, 0, :], axis=1)
        mean_length = float(np.mean(lengths))

    return density, float(len(cracks)), mean_length
