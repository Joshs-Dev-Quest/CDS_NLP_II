"""Main pipeline, currently limited to loading and validating prepared data."""

from pathlib import Path

from nlp_project.data.loader import LoadedDataset, load_dataset


def run_pipeline(
    questions_csv: str | Path,
    variants_csv: str | Path,
    image_dir: str | Path,
) -> LoadedDataset:
    """Load the dataset for subsequent pipeline stages."""
    # Load question text and reference answers; IDs, categories and annotations;
    # variants and their links to original questions; and image paths.
    # Image files are checked for existence, but their contents are not loaded.
    dataset = load_dataset(
        questions_csv=questions_csv,
        variants_csv=variants_csv,
        image_dir=image_dir,
    )
    return dataset
