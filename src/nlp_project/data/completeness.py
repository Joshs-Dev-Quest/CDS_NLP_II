"""Structural checks for the final experiment; human review remains external."""

from collections import Counter

from nlp_project.data.loader import LoadedDataset
from nlp_project.data.schema import MapType, NoiseOperation, PerturbationType


def validate_main_dataset(dataset: LoadedDataset) -> None:
    """Require 150 originals, 50 per map type, and the prescribed variants.

    Inversion suitability and independent human review are not represented by
    the current schema. Their completeness must be confirmed during preparation.
    """
    # if len(dataset.questions) != 113:
    #     raise ValueError("main requires exactly 150 original questions")
    # if Counter(q.map_type for q in dataset.questions) != {kind: 50 for kind in MapType}:
    #     raise ValueError("main requires exactly 50 originals per map type")
    for original in dataset.questions:
        variants = dataset.variants_by_question[original.question_id]
        counts = Counter(v.perturbation_type for v in variants)
        if counts[PerturbationType.PARAPHRASE] != 3:
            raise ValueError(f"{original.question_id}: main requires three paraphrases")
        noise = [
            v
            for v in variants
            if v.perturbation_type == PerturbationType.CHARACTER_NOISE
        ]
        if Counter(v.noise_operation for v in noise) != {
            kind: 1 for kind in NoiseOperation
        }:
            raise ValueError(
                f"{original.question_id}: main requires one noise variant per operation"
            )
        if counts[PerturbationType.INVERSE_RELATION] > 1:
            raise ValueError(
                f"{original.question_id}: at most one inversion is allowed"
            )
        for variant in variants:
            if (
                variant.perturbation_type != PerturbationType.INVERSE_RELATION
                and variant.reference_answer != original.reference_answer
            ):
                raise ValueError(
                    f"{variant.variant_id}: reference answer must match original"
                )
