from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "TornadoLabs/howto100m"
CATEGORY = "Pets and Animals"

PROJECT_DIR = Path(__file__).resolve().parent.parent
METADATA_DIR = PROJECT_DIR / "data" / "metadata"
OUTPUT_CSV = METADATA_DIR / "pets_metadata.csv"


def load_captions() -> pd.DataFrame:
    print("[1/4] Downloading captions.parquet...")

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename="captions.parquet",
        repo_type="dataset",
    )

    df = pd.read_parquet(path)

    print(f"Loaded annotations: {len(df):,}")
    return df


def load_metadata() -> pd.DataFrame:
    print("[2/4] Downloading metadata.jsonl...")

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename="metadata.jsonl",
        repo_type="dataset",
        local_dir=METADATA_DIR,
    )

    df = pd.read_json(path, lines=True)

    print(f"Loaded metadata records: {len(df):,}")
    return df


def main():
    captions = load_captions()
    metadata = load_metadata()

    print("\n[3/4] Filtering Pets and Animals...")

    pets = captions[
        (captions["category_1"] == CATEGORY)
        & captions["category_2"].notna()
        ].copy()

    print(f"Annotations in category: {len(pets):,}")
    print(f"Subcategories: {pets['category_2'].nunique()}")

    # Объединяем аннотации и метаданные.
    merged = pets.merge(
        metadata,
        on="video_id",
        how="left",
    )

    # Оставляем только записи с прямой ссылкой на видео.
    merged["video_url"] = merged["video_url"].fillna("").str.strip()

    available = merged[
        merged["video_url"].str.startswith(
            ("http://", "https://"),
            na=False,
        )
    ].copy()

    # Одно видео может иметь несколько аннотаций.
    # Оставляем одну запись на video_id.
    available = available.drop_duplicates(subset=["video_id"])

    # Сортируем по подкатегории.
    available = available.sort_values(
        by=["category_2", "video_id"]
    )

    print(f"\nAnnotations before filtering: {len(merged):,}")
    print(f"Videos with direct URL: {len(available):,}")
    print(f"Skipped records: {len(merged) - len(available):,}")

    print("\n=== AVAILABLE VIDEOS BY SUBCATEGORY ===")

    summary = (
        available.groupby("category_2")
        .agg(
            videos=("video_id", "nunique"),
            annotations=("task_id", "count"),
        )
        .sort_values("videos", ascending=False)
    )

    print(summary.to_string())

    print("\n[4/4] Saving results...")

    available.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nCompleted.")
    print(f"CSV: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
