from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from main import iter_videos
from smolvlm_video_classifier import SmolVLMVideoClassifier, match_class

PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_DIR / "data" / "video"
PROMPTS_DIR = PROJECT_DIR / "prompts"
EXAMPLES_DIR = PROJECT_DIR / "examples"
FRAMES_PER_VIDEO = 5
MAX_EXAMPLES_PER_CLASS = 100
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def iter_random_frames(video_path: Path, count: int = FRAMES_PER_VIDEO):
    """Выбирает случайные кадры видео по индексам из метаданных."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise IOError(f"Unreadable video: {video_path}")

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise ValueError(f"Invalid frame count: {video_path}")

        frame_indices = sorted(random.sample(range(frame_count), min(count, frame_count)))
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if success:
                yield frame_index, frame
    finally:
        capture.release()


def _load_font() -> ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, 20)
        except OSError:
            continue
    return ImageFont.load_default()


def save_labeled_frame(
        frame,
        actual_class: str,
        predicted_class: str,
        output_path: Path,
        font: ImageFont.ImageFont,
) -> None:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    label = f"Actual: {actual_class} | Predicted: {predicted_class}"
    color = (0, 128, 0) if actual_class == predicted_class else (220, 0, 0)

    text_canvas = Image.new("RGB", (1, 1), "white")
    text_bounds = ImageDraw.Draw(text_canvas).textbbox((0, 0), label, font=font)
    header_height = 40
    canvas_width = max(image.width, text_bounds[2] + 20)
    result = Image.new("RGB", (canvas_width, image.height + header_height), "white")
    draw = ImageDraw.Draw(result)
    draw.text((10, 8), label, fill=color, font=font)
    result.paste(image, ((canvas_width - image.width) // 2, header_height))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path, format="PNG")


def count_examples(directory: Path) -> int:
    return sum(1 for path in directory.glob("*.png") if path.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сохраняет примеры классификации случайных кадров видео."
    )
    parser.add_argument(
        "prompt_name",
        help="Имя файла в prompts/ без расширения .txt, например prompt1",
    )
    args = parser.parse_args()

    if Path(args.prompt_name).name != args.prompt_name or args.prompt_name in {".", ".."}:
        parser.error("prompt_name должен быть именем файла без пути")

    prompt_path = PROMPTS_DIR / f"{args.prompt_name}.txt"
    if not VIDEO_DIR.is_dir():
        raise FileNotFoundError(f"Video directory not found: {VIDEO_DIR}")
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Prompt file is empty: {prompt_path}")

    videos = [
        (category, path)
        for category, path in iter_videos(VIDEO_DIR)
        if path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    random.shuffle(videos)
    print(f"Found {len(videos)} videos in {VIDEO_DIR}")

    true_dir = EXAMPLES_DIR / f"{args.prompt_name}_true"
    false_dir = EXAMPLES_DIR / f"{args.prompt_name}_false"
    saved_counts = {
        true_dir: count_examples(true_dir),
        false_dir: count_examples(false_dir),
    }
    if all(count >= MAX_EXAMPLES_PER_CLASS for count in saved_counts.values()):
        print("Both example folders already contain at least 100 PNGs.")
        return

    font = _load_font()
    classifier = SmolVLMVideoClassifier()
    try:
        for actual_class, video_path in tqdm(videos, desc="Видео", unit="видео"):
            if all(count >= MAX_EXAMPLES_PER_CLASS for count in saved_counts.values()):
                break
            try:
                for frame_index, frame in iter_random_frames(video_path):
                    if all(
                            count >= MAX_EXAMPLES_PER_CLASS
                            for count in saved_counts.values()
                    ):
                        break
                    answer = classifier.classify_frame(frame, prompt)
                    predicted_class = match_class(answer, classifier.classes) or "Unknown"
                    is_correct = actual_class == predicted_class
                    output_dir = true_dir if is_correct else false_dir
                    if saved_counts[output_dir] >= MAX_EXAMPLES_PER_CLASS:
                        continue
                    output_path = output_dir / (
                        f"{actual_class}_{video_path.stem}_frame_{frame_index:06d}.png"
                    )
                    name = output_path.stem
                    suffix = 1
                    while output_path.exists():
                        output_path = output_dir / f"{name}_{suffix}.png"
                        suffix += 1
                    save_labeled_frame(
                        frame, actual_class, predicted_class, output_path, font
                    )
                    saved_counts[output_dir] += 1
            except Exception as error:
                tqdm.write(
                    f"Ошибка на {video_path.name}: {type(error).__name__}: {error}"
                )
    finally:
        classifier.close()

    print(
        f"Examples in {true_dir}: {saved_counts[true_dir]}; "
        f"in {false_dir}: {saved_counts[false_dir]}"
    )


if __name__ == "__main__":
    main()
