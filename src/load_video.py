from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

PROJECT_DIR = Path(__file__).resolve().parent.parent
METADATA_CSV = PROJECT_DIR / "data" / "metadata" / "pets_metadata.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "video"
MIN_VIDEOS_PER_CATEGORY = 5
MAX_VIDEO_SIZE = 1024 ** 3
CHUNK_SIZE = 1024 * 1024
TIMEOUT_SECONDS = 60

INVALID_PATH_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class VideoTooLargeError(Exception):
    pass


def load_video_groups(csv_path: Path) -> dict[str, dict[str, dict[str, str]]]:
    groups: dict[str, dict[str, dict[str, str]]] = {}

    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"video_id", "category_2", "video_url"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required CSV columns: {missing}")

        for row in reader:
            video_id = (row.get("video_id") or "").strip()
            category = (row.get("category_2") or "").strip()
            video_url = (row.get("video_url") or "").strip()
            parsed_url = urlsplit(video_url)

            if (
                    not video_id
                    or not category
                    or parsed_url.scheme not in {"http", "https"}
                    or not parsed_url.netloc
            ):
                continue

            groups.setdefault(category, {}).setdefault(video_id, row)

    return groups


def eligible_video_groups(
        groups: dict[str, dict[str, dict[str, str]]],
) -> dict[str, dict[str, dict[str, str]]]:
    return {
        category: videos
        for category, videos in groups.items()
        if len(videos) >= MIN_VIDEOS_PER_CATEGORY
    }


def safe_path_component(value: str) -> str:
    component = INVALID_PATH_CHARACTERS.sub("_", value).strip(" .")
    if component.upper() in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(
            r"(?:COM|LPT)[1-9]", component, re.IGNORECASE
    ):
        component = f"_{component}"
    return component


def get_metadata_size(video: dict[str, str]) -> int | None:
    try:
        size = int(float(video.get("size_bytes") or ""))
    except (TypeError, ValueError):
        return None
    return size if size >= 0 else None


def download_video(video: dict[str, str], category_dir: Path) -> tuple[str, str]:
    video_id = safe_path_component((video.get("video_id") or "").strip())
    if not video_id:
        return "failed", "missing video_id"

    if (get_metadata_size(video) or 0) > MAX_VIDEO_SIZE:
        return "too_large", "size_bytes exceeds 1 GiB"

    target_path = category_dir / f"{video_id}.mp4"
    if target_path.exists():
        return "exists", "already downloaded"

    temp_path = target_path.with_name(f"{target_path.name}.part")

    try:
        category_dir.mkdir(parents=True, exist_ok=True)
        request = Request(
            video["video_url"],
            headers={"User-Agent": "Mozilla/5.0"},
        )

        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            content_length = response.headers.get("Content-Length")
            try:
                expected_size = int(content_length) if content_length else None
            except ValueError:
                expected_size = None

            if expected_size is not None and expected_size > MAX_VIDEO_SIZE:
                return "too_large", "Content-Length exceeds 1 GiB"

            total_size = 0
            with temp_path.open("wb") as output_file:
                while True:
                    chunk = response.read(
                        min(CHUNK_SIZE, MAX_VIDEO_SIZE - total_size + 1)
                    )
                    if not chunk:
                        break
                    total_size += len(chunk)
                    if total_size > MAX_VIDEO_SIZE:
                        raise VideoTooLargeError
                    output_file.write(chunk)

            if expected_size is not None and total_size != expected_size:
                return "failed", "download size does not match Content-Length"

        os.replace(temp_path, target_path)
        return "downloaded", f"{total_size} bytes"
    except VideoTooLargeError:
        return "too_large", "download exceeded 1 GiB"
    except (OSError, URLError, TimeoutError, ValueError) as error:
        return "failed", str(error)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> None:
    if not METADATA_CSV.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {METADATA_CSV}")

    groups = eligible_video_groups(load_video_groups(METADATA_CSV))
    print(f"Eligible categories: {len(groups)}")

    totals = {"downloaded": 0, "exists": 0, "too_large": 0, "failed": 0}
    for category, videos in sorted(groups.items()):
        category_name = safe_path_component(category)
        if not category_name:
            print(f"Skipping category with invalid name: {category!r}")
            continue

        print(f"\n{category}: {len(videos)} videos")
        category_dir = OUTPUT_DIR / category_name
        for video in videos.values():
            status, details = download_video(video, category_dir)
            totals[status] += 1
            print(f"  {video['video_id']}: {status} ({details})")

    print("\nSummary:")
    for status, count in totals.items():
        print(f"  {status}: {count}")


if __name__ == "__main__":
    main()
