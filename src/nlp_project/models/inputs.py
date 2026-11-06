"""Build the ordered input collection shared by both models, without I/O."""

from nlp_project.data.loader import LoadedDataset
from nlp_project.data.validation import validate_unique_ids
from nlp_project.models.contracts import InferenceInput


def build_inference_inputs(dataset: LoadedDataset) -> tuple[InferenceInput, ...]:
    """Preserve original order, emitting each original followed by its variants.

    The loader already validates CSV records. Recheck links and IDs here because
    LoadedDataset contains mutable collections and can be constructed manually.
    Reject missing/extra groups or image mappings rather than silently dropping
    inputs. Images are not opened or transformed. No experiment-size or human
    review checks are performed at this stage; small pilot datasets are allowed.
    """
    question_ids = {question.question_id for question in dataset.questions}
    if set(dataset.variants_by_question) != question_ids:
        raise ValueError("variant groups must match the original question IDs")
    if set(dataset.image_paths) != question_ids:
        raise ValueError("image mappings must match the original question IDs")
    variants = [
        variant for group in dataset.variants_by_question.values() for variant in group
    ]
    validate_unique_ids(dataset.questions, variants)

    inputs = []
    for question in dataset.questions:
        shared = {
            "original_question_id": question.question_id,
            "map_id": question.map_id,
            "image_path": dataset.image_paths[question.question_id],
        }
        inputs.append(InferenceInput(**shared, question=question.question))
        for variant in dataset.variants_by_question[question.question_id]:
            if variant.original_question_id != question.question_id:
                raise ValueError(
                    f"variant {variant.variant_id!r} is grouped under the wrong original"
                )
            inputs.append(
                InferenceInput(
                    **shared,
                    question=variant.question,
                    variant_id=variant.variant_id,
                    perturbation_type=variant.perturbation_type,
                )
            )
    return tuple(inputs)
