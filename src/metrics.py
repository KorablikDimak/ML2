from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from error_matrix import make_error_matrix, save_error_matrix

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_DIR / "prompts"
RESULTS_DIR = PROJECT_DIR / "results"


def load_middle_results(
        middle_dir: Path,
) -> dict[tuple[str, str], dict[str, float]]:
    """Читает CSV из results/<promptname>_middle/<category>/ для расчёта метрик."""
    results: dict[tuple[str, str], dict[str, float]] = {}
    if not middle_dir.is_dir():
        return results
    for category_dir in sorted(middle_dir.iterdir()):
        if not category_dir.is_dir():
            continue
        for csv_path in sorted(category_dir.glob("*.csv")):
            probabilities: dict[str, float] = {}
            with csv_path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    probabilities[row["class"]] = float(row["probability"])
            results[(category_dir.name, csv_path.stem)] = probabilities
    return results


def discover_classes(
        results: dict[tuple[str, str], dict[str, float]],
) -> list[str]:
    """Определяет классы по категориям и вероятностям в промежуточных CSV."""
    classes = set()
    for (true_class, _video_name), probabilities in results.items():
        classes.add(true_class)
        classes.update(probabilities)
    return sorted(classes)


def compute_metrics(
        results: dict[tuple[str, str], dict[str, float]],
        classes: list[str],
) -> dict:
    """Считает Accuracy, Precision, Recall, F1 и Top-K accuracy."""
    if not results:
        return {"total_videos": 0}

    correct_top1 = 0
    correct_top_k = [0] * len(classes)
    evaluated = 0
    confusion = {c: {p: 0 for p in classes} for c in classes}
    predicted_counts = {c: 0 for c in classes}
    true_counts = {c: 0 for c in classes}

    for (true_class, _video_name), probabilities in results.items():
        if true_class not in classes or not probabilities:
            continue

        sorted_classes = sorted(
            probabilities.items(), key=lambda item: item[1], reverse=True
        )
        if not sorted_classes:
            continue

        evaluated += 1
        pred_top1 = sorted_classes[0][0]
        true_counts[true_class] += 1

        if pred_top1 in classes:
            predicted_counts[pred_top1] += 1
            confusion[true_class][pred_top1] += 1

        if pred_top1 == true_class:
            correct_top1 += 1
        predicted_classes = [name for name, _ in sorted_classes]
        for k in range(1, len(classes) + 1):
            if true_class in predicted_classes[:k]:
                correct_top_k[k - 1] += 1

    if evaluated == 0:
        return {"total_videos": len(results), "evaluated_videos": 0}

    precisions = []
    recalls = []
    f1_scores = []
    for c in classes:
        tp = confusion[c][c]
        fp = predicted_counts[c] - tp
        fn = true_counts[c] - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    metrics = {
        "total_videos": len(results),
        "evaluated_videos": evaluated,
        "accuracy": correct_top1 / evaluated,
        "macro_precision": sum(precisions) / len(precisions),
        "macro_recall": sum(recalls) / len(recalls),
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "per_class": {
            c: {
                "true_count": true_counts[c],
                "predicted_count": predicted_counts[c],
                "precision": precisions[i],
                "recall": recalls[i],
                "f1": f1_scores[i],
            }
            for i, c in enumerate(classes)
        },
    }
    metrics.update({
        f"top_{k}_accuracy": correct_top_k[k - 1] / evaluated
        for k in range(1, len(classes) + 1)
    })
    return metrics


def save_top_k_accuracy(
        metrics: dict,
        classes: list[str],
        output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["K", "accuracy"])
        for k in range(1, len(classes) + 1):
            writer.writerow([k, metrics.get(f"top_{k}_accuracy", 0.0)])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Рассчитывает метрики для результатов выбранного prompt."
    )
    parser.add_argument(
        "prompt_name",
        help="Имя файла в prompts/ без расширения .txt, например prompt1",
    )
    args = parser.parse_args()

    prompt_path = PROMPTS_DIR / f"{args.prompt_name}.txt"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    middle_dir = RESULTS_DIR / f"{args.prompt_name}_middle"
    metrics_path = RESULTS_DIR / f"{args.prompt_name}_metrix.json"
    top_k_path = RESULTS_DIR / "top_k_accuracy.csv"

    middle_results = load_middle_results(middle_dir)
    classes = discover_classes(middle_results)
    metrics = compute_metrics(middle_results, classes)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    save_top_k_accuracy(metrics, classes, top_k_path)

    if classes:
        error_matrix = make_error_matrix(middle_results, classes)
        error_matrix_path = (
                RESULTS_DIR / f"{args.prompt_name}_error_matrix.png"
        )
        save_error_matrix(error_matrix, classes, error_matrix_path)

    print(f"Metrics saved to {metrics_path}")
    print(f"Top-K accuracy saved to {top_k_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
