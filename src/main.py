from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from smolvlm_video_classifier import SmolVLMVideoClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_DIR / "data" / "video"
PROMPTS_DIR = PROJECT_DIR / "prompts"
RESULTS_DIR = PROJECT_DIR / "results"

# Сколько видео обрабатывать одновременно (отдельный процесс со своей
# моделью на GPU). Память GPU: ~1.5 ГБ на процесс при float16.
NUM_WORKERS = 1
_WORKER_PROMPT_PATH: Path | None = None
_WORKER_MIDDLE_DIR: Path | None = None


def iter_videos(video_dir: Path):
    """Все видеофайлы в data/video/<category>/<file>.mp4."""
    extensions = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
    for category_dir in sorted(video_dir.iterdir()):
        if not category_dir.is_dir():
            continue
        for video_path in sorted(category_dir.iterdir()):
            if video_path.is_file() and video_path.suffix.lower() in extensions:
                yield category_dir.name, video_path


def save_middle_result(
        category: str,
        video_name: str,
        probabilities: dict[str, float],
        middle_dir: Path,
) -> None:
    """Сохраняет вероятности в results/<promptname>_middle/<category>/."""
    category_dir = middle_dir / category
    category_dir.mkdir(parents=True, exist_ok=True)
    out_path = category_dir / f"{video_name}.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "probability"])
        for class_name, probability in probabilities.items():
            writer.writerow([class_name, f"{probability:.6f}"])


def process_video(task: tuple[str, str, Path]) -> tuple[str, str, str]:
    """Обрабатывает одно видео в отдельном процессе (модель грузится
    один раз на процесс и переиспользуется для всех видео пула).

    Возвращает (категория, имя видео, описание) — либо успех, либо ошибку.
    """
    category, video_name, video_path = task
    classifier = _get_worker_classifier()
    try:
        if _WORKER_PROMPT_PATH is None or _WORKER_MIDDLE_DIR is None:
            raise RuntimeError("Worker paths have not been initialized.")
        probabilities = classifier.classify_video(
            video_path, _WORKER_PROMPT_PATH
        )
        save_middle_result(
            category, video_name, probabilities, _WORKER_MIDDLE_DIR
        )
        return category, video_name, "ok"
    except Exception as error:
        return category, video_name, f"{type(error).__name__}: {error}"


# Экземпляр классификатора на процесс-воркер (ленивая загрузка).
_WORKER_CLASSIFIER: SmolVLMVideoClassifier | None = None


def _initialize_worker(prompt_path: Path, middle_dir: Path) -> None:
    global _WORKER_PROMPT_PATH, _WORKER_MIDDLE_DIR
    _WORKER_PROMPT_PATH = prompt_path
    _WORKER_MIDDLE_DIR = middle_dir


def _get_worker_classifier() -> SmolVLMVideoClassifier | None:
    global _WORKER_CLASSIFIER
    if _WORKER_CLASSIFIER is None:
        _WORKER_CLASSIFIER = SmolVLMVideoClassifier()
    return _WORKER_CLASSIFIER


def _worker_cleanup() -> None:
    global _WORKER_CLASSIFIER
    if _WORKER_CLASSIFIER is not None:
        _WORKER_CLASSIFIER.close()
        _WORKER_CLASSIFIER = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Классифицирует видео с выбранным prompt-файлом."
    )
    parser.add_argument(
        "prompt_name",
        help="Имя файла в prompts/ без расширения .txt, например prompt1",
    )
    args = parser.parse_args()

    prompt_path = PROMPTS_DIR / f"{args.prompt_name}.txt"
    middle_dir = RESULTS_DIR / f"{args.prompt_name}_middle"

    if not VIDEO_DIR.is_dir():
        raise FileNotFoundError(f"Video directory not found: {VIDEO_DIR}")
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    videos = list(iter_videos(VIDEO_DIR))
    print(f"Found {len(videos)} videos in {VIDEO_DIR}")

    tasks = [
        (category, video_path.stem, video_path)
        for category, video_path in videos
    ]

    # Прогон по всем видео в NUM_WORKERS процессов (каждый процесс
    # держит свою модель; видео внутри процесса обрабатываются подряд).
    workers = max(1, NUM_WORKERS)
    with Pool(
            processes=workers,
            initializer=_initialize_worker,
            initargs=(prompt_path, middle_dir),
    ) as pool:
        video_bar = tqdm(total=len(tasks), desc="Видео", unit="видео")
        try:
            for category, video_name, status in pool.imap_unordered(process_video, tasks):
                if status != "ok":
                    tqdm.write(f"  Ошибка на {video_name}: {status}")
                video_bar.update(1)
        finally:
            video_bar.close()

    print(f"\nResults saved to {middle_dir}")


if __name__ == "__main__":
    main()
