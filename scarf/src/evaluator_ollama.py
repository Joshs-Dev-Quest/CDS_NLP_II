import os
import logging
from typing import List, Dict, Any, Optional
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
# Note: RagasEvaluatorChain is for LangSmith integration; we won't use it directly here.

class EvaluatorOllama:
    """
    Evaluator that uses Ollama models via RAGAS to compute RAG metrics.
    Expects the following configuration (passed as kwargs):
        - base_url: Ollama server URL (e.g., "http://localhost:11434")
        - model: name of the Ollama model to use as judge (e.g., "llama3.2:3b")
        - embeddings_model: name of the Ollama embeddings model (default "nomic-embed-text")
    """
    def __init__(self, **kwargs):
        self.base_url = kwargs.get("base_url")
        self.model = kwargs.get("model")
        self.embeddings_model = kwargs.get("embeddings_model")
        self.api_key = kwargs.get("api_key")  # not used for Ollama

        # Define which metrics to use
        self.metrics = [
            answer_relevancy,
            faithfulness,
            context_precision,
            context_recall
        ]

        # Initialise the judge LLM and embeddings (this is the LangChain model RAGAS will use)
        self.judge_llm = OllamaLLM(
            base_url=self.base_url,
            model=self.model,
            temperature=0,
            timeout=7200
        )

        self.embeddings = OllamaEmbeddings(base_url=self.base_url, model=self.embeddings_model)

        logging.info(f"EvaluatorOllama: {self.base_url}, model={self.model}, embeddings={self.embeddings_model}")

    def _prepare_dataset(self, interactions: List[Dict]) -> Dataset:
        """
        Convert SCARF interaction list into a Hugging Face Dataset compatible with ragas.evaluate().
        """
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": []  # some metrics need this
        }

        for interaction in interactions:
            question, answer, expected, contexts = self._extract_interaction(interaction)

            data["question"].append(question)
            data["answer"].append(answer)
            # RAGAS expects contexts as a list of strings per question
            data["contexts"].append(contexts if isinstance(contexts, list) else [])
            data["ground_truth"].append(expected if expected else "")

        return Dataset.from_dict(data)

    def _extract_interaction(self, interaction: dict):
        """
        Extract fields from a SCARF interaction dict.
        Returns (question, answer, expected_response, contexts).
        """
        question = interaction.get('question')
        answer = interaction.get('text_response')
        expected_response = interaction.get('expected_response')

        # Retrieve contexts from the stored full_response
        full_response = interaction.get('full_response', {})
        if isinstance(full_response, dict):
            # Look for the actual retrieved text chunks
            contexts = full_response.get('retrieved_chunks', [])
        else:
            contexts = []

        # Ensure contexts is a list (it should be, but safeguard)
        if not isinstance(contexts, list):
            contexts = []

        return question, answer, expected_response, contexts

    def evaluate_model(self, data_interaction: List[dict]) -> List[dict]:
        """
        Evaluate all interactions using RAGAS.
        Returns a list of dictionaries, each containing one metric score per question.
        """
        if not data_interaction:
            logging.warning("No data interactions found to evaluate.")
            return []

        # Prepare dataset
        dataset = self._prepare_dataset(data_interaction)

        # Run evaluation
        # Note: we pass the judge_llm explicitly to the evaluate function
        result = evaluate(
            dataset,
            metrics=self.metrics,
            llm=self.judge_llm,  # This is the key change from the old version
            embeddings=self.embeddings,
            batch_size=1,
        )

        df = result.to_pandas()

        # result is a Dataset with one row per input and columns for each metric score
        # Convert to list of dicts matching the expected output format of evaluator_gpt.py
        evaluation_results = []
        for i, interaction in enumerate(data_interaction):
            for metric in self.metrics:
                # The result[metric_name] is a list of scores; access by index
                metric_name = metric.name
                if metric_name in df.columns:
                    score = df.iloc[i][metric_name]
                    evaluation_results.append({
                        "framework": interaction.get('framework', ''),
                        "filename": interaction.get('filename', ''),
                        "file_path": interaction.get('file_path', ''),
                        "question": interaction.get('question', ''),
                        "text_response": interaction.get('text_response', ''),
                        "full_response": interaction.get('full_response', {}),
                        "expected_response": interaction.get('expected_response', ''),
                        "metric": metric_name,
                        "score": float(score),  # ensure it's a native float
                        "reason": ""  # RAGAS doesn't provide per-question reasons in this format
                    })
                else:
                    logging.warning(f"Metric {metric_name} not found in results")

        return evaluation_results
