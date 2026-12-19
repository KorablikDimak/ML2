from __future__ import annotations

from pathlib import Path

import numpy as np


def make_error_matrix(
        results: dict[tuple[str, str], dict[str, float]],
        classes: list[str],
) -> np.ndarray:
    """Строит матрицу долей: строки — предсказанные классы, столбцы — фактические."""
    class_indices = {class_name: index for index, class_name in enumerate(classes)}
    counts = np.zeros((len(classes), len(classes)), dtype=float)

    for (actual_class, _video_name), probabilities in results.items():
        if actual_class not in class_indices or not probabilities:
            continue

        predicted_class = max(probabilities, key=probabilities.get)
        if predicted_class in class_indices:
            counts[class_indices[predicted_class], class_indices[actual_class]] += 1

    actual_counts = counts.sum(axis=0, keepdims=True)
    return np.divide(
        counts,
        actual_counts,
        out=np.zeros_like(counts),
        where=actual_counts != 0,
    )


def save_error_matrix(
        matrix: np.ndarray,
        classes: list[str],
        output_path: str | Path,
) -> None:
    """Сохраняет матрицу ошибок в PNG с цветовой шкалой 0–100%."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(
        figsize=(max(8, len(classes)), max(6, len(classes) * 0.8))
    )
    color_map = LinearSegmentedColormap.from_list("red_green", ["red", "green"])
    image = axis.imshow(matrix, cmap=color_map, vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(classes)))
    axis.set_xticklabels(classes, rotation=45, ha="right")
    axis.set_yticks(range(len(classes)))
    axis.set_yticklabels(classes)
    axis.set_xlabel("Actual class")
    axis.set_ylabel("Predicted class")
    axis.set_title("Error matrix")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)