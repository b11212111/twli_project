from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from .crackdect_adapter import detect_cracks_single


def crop_roi(
    gray: np.ndarray,
    roi: Optional[tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Apply the same (x0, y0, x1, y1) ROI convention as preprocessing."""
    if roi is None:
        return gray

    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
        raise ValueError(
            f"ROI {roi} 超出圖片範圍，圖片尺寸 (W,H)="
            f"({gray.shape[1]},{gray.shape[0]})"
        )
    return gray[y0:y1, x0:x1]


def draw_crack_overlay(
    gray: np.ndarray,
    cracks: np.ndarray,
    *,
    line_color: tuple[int, int, int] = (0, 0, 255),
    line_width: int = 3,
    label_lines: Sequence[str] = (),
) -> np.ndarray:
    """Draw CrackDect's crack segments on a grayscale ROI and return BGR image.

    CrackDect 0.2 creates the endpoint coordinates in (row, column) order;
    OpenCV drawing coordinates are (x, y) = (column, row), so axes are swapped.
    """
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    crack_array = np.asarray(cracks, dtype=np.float32)

    if crack_array.size:
        crack_array = crack_array.reshape(-1, 2, 2)
        h, w = gray.shape[:2]
        for start, end in crack_array:
            row0, col0 = start
            row1, col1 = end
            p0 = (
                int(np.clip(round(float(col0)), 0, w - 1)),
                int(np.clip(round(float(row0)), 0, h - 1)),
            )
            p1 = (
                int(np.clip(round(float(col1)), 0, w - 1)),
                int(np.clip(round(float(row1)), 0, h - 1)),
            )
            cv2.line(canvas, p0, p1, line_color, thickness=line_width, lineType=cv2.LINE_AA)

    y = 28
    for line in label_lines:
        cv2.putText(
            canvas,
            str(line),
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 26

    return canvas


def save_crack_overlays(
    image_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    roi: Optional[tuple[int, int, int, int]] = None,
    crackdect_parameters: Optional[dict] = None,
    cycles: Optional[np.ndarray] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    max_grid_images: int = 12,
):
    """Detect and save CrackDect overlays for all test images.

    A contact sheet of up to ``max_grid_images`` samples is also saved for
    quick inspection. Individual overlay images are saved for every test sample.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = crackdect_parameters or {}

    records = []
    grid_images = []
    grid_titles = []

    total = len(image_paths)
    for index, image_path in enumerate(image_paths):
        image_path = Path(image_path)
        gray_full = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray_full is None:
            raise ValueError(f"OpenCV 無法讀取測試圖片：{image_path}")
        gray = crop_roi(gray_full, roi)

        density, cracks, threshold_density = detect_cracks_single(
            gray, **parameters
        )
        crack_count = int(len(cracks))
        cycle_value = float(np.asarray(cycles).reshape(-1)[index]) if cycles is not None else None
        true_value = float(np.asarray(y_true).reshape(-1)[index]) if y_true is not None else None
        pred_value = float(np.asarray(y_pred).reshape(-1)[index]) if y_pred is not None else None

        label_lines = [
            f"CrackDect rho x1000: {density * 1000:.4g}",
            f"Crack count: {crack_count}",
        ]
        if cycle_value is not None:
            label_lines.append(f"Current cycles: {cycle_value:g}")
        if true_value is not None and pred_value is not None:
            label_lines.append(f"Next rho x1000 true/pred: {true_value:.4g} / {pred_value:.4g}")

        overlay = draw_crack_overlay(gray, cracks, label_lines=label_lines)

        filename = f"{index:04d}_{image_path.stem}_cracks.png"
        overlay_path = output_dir / filename
        if not cv2.imwrite(str(overlay_path), overlay):
            raise OSError(f"無法寫入裂紋視覺化圖片：{overlay_path}")

        records.append(
            {
                "image_path": str(image_path),
                "overlay_path": str(overlay_path),
                "cycles": cycle_value,
                "crack_density": density,
                "crack_count": crack_count,
                "threshold_density": threshold_density,
                "true_next_density": true_value,
                "pred_next_density": pred_value,
            }
        )

        if len(grid_images) < max(0, max_grid_images):
            grid_images.append(overlay)
            title_parts = [image_path.name, f"rho={density:.4g}", f"N={crack_count}"]
            if cycle_value is not None:
                title_parts.append(f"cycles={cycle_value:g}")
            grid_titles.append(" | ".join(title_parts))

        print(f"CrackDect overlay: {index + 1}/{total} - {image_path.name}")

    if grid_images:
        _save_contact_sheet(
            grid_images,
            grid_titles,
            output_dir / "test_cracks_grid.png",
        )

    return records


def _save_contact_sheet(images, titles, output_path: Path):
    import matplotlib.pyplot as plt

    count = len(images)
    columns = min(3, count)
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4 * rows), squeeze=False)

    for index, ax in enumerate(axes.flat):
        if index >= count:
            ax.axis("off")
            continue
        rgb = cv2.cvtColor(images[index], cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(titles[index], fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def plot_parity_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path | str,
    tolerance: float = 0.05,
):
    """繪製 y_pred vs y_true 的對角預測熱圖（Parity Plot），包含 y=x 與 +-5% 誤差虛線。"""
    y_t = np.asarray(y_true, dtype=np.float32).ravel()
    y_p = np.asarray(y_pred, dtype=np.float32).ravel()

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    # 1. 利用高斯核密度估計計算點的密度，呈現熱圖顏色 (Heatmap)
    try:
        xy = np.vstack([y_t, y_p])
        density = gaussian_kde(xy)(xy)
        idx = density.argsort()
        x_plot, y_plot, c_plot = y_t[idx], y_p[idx], density[idx]
        scatter = ax.scatter(x_plot, y_plot, c=c_plot, cmap="plasma", s=40, alpha=0.85, edgecolors="none")
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Sample Density (Heatmap)", fontsize=10)
    except Exception:
        ax.scatter(y_t, y_p, c="#1f77b4", s=35, alpha=0.75, edgecolors="k", linewidths=0.5)

    # 2. 決定座標範圍 (保持正方形比例)
    min_val = max(0.0, min(float(np.min(y_t)), float(np.min(y_p))) * 0.85)
    max_val = max(float(np.max(y_t)), float(np.max(y_p))) * 1.15
    if np.isclose(min_val, max_val):
        min_val, max_val = 0.0, 1.0

    ref_line = np.linspace(min_val, max_val, 150)

    # 3. 繪製 y = x 完美擬合實線
    ax.plot(ref_line, ref_line, "k-", linewidth=1.8, label="Ideal: $y = x$")

    # 4. 繪製 +-5% 誤差虛線與半透明填充區
    upper_band = ref_line * (1.0 + tolerance)
    lower_band = ref_line * (1.0 - tolerance)
    ax.plot(ref_line, upper_band, "r--", linewidth=1.2, label=f"+{int(tolerance*100)}% Error Bound")
    ax.plot(ref_line, lower_band, "b--", linewidth=1.2, label=f"-{int(tolerance*100)}% Error Bound")
    ax.fill_between(ref_line, lower_band, upper_band, color="gray", alpha=0.15, label=f"±{int(tolerance*100)}% Region")

    # 5. 計算評估指標
    mae = float(np.mean(np.abs(y_t - y_p)))
    ss_res = np.sum((y_t - y_p) ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    metrics_text = f"MAE = {mae:.4f}\n$R^2$ = {r2:.4f}\nSamples = {len(y_t)}"
    ax.text(
        0.05, 0.93, metrics_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="#cccccc")
    )

    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("True Next Density ($y_{true}$)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted Next Density ($y_{pred}$)", fontsize=11, fontweight="bold")
    ax.set_title("Prediction Parity Heatmap (with ±5% Bounds)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)