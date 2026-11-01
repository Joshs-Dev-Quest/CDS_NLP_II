"""Support running the package with python -m nlp_project."""

from nlp_project.pipeline import run_pipeline


if __name__ == "__main__":
    dataset = run_pipeline(
        questions_csv="data/processed/original_questions.csv",
        variants_csv="data/processed/question_variants.csv",
        image_dir="data/raw/images",
    )
    variant_count = 0
    for variants in dataset.variants_by_question.values():
        variant_count += len(variants)
    print(
        f"Loaded {len(dataset.questions)} original questions and {variant_count} variants."
    )
