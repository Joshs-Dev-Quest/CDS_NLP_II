"""MLflow client checks executed inside a disposable MLflow container."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow.tracking import MlflowClient


ARTIFACT_PATH = "checks/result.txt"
ARTIFACT_TEXT = "Integration test artifact\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id", help="Verify an existing run instead of creating one."
    )
    args = parser.parse_args()
    client = MlflowClient(tracking_uri="http://mlflow:5000")

    run_id = args.run_id
    if run_id is None:
        experiment_id = client.create_experiment("compose-integration-check")
        run_id = client.create_run(experiment_id).info.run_id
        client.log_param(run_id, "learning_rate", "0.001")
        client.log_metric(run_id, "validation_accuracy", 0.875)
        client.log_text(run_id, ARTIFACT_TEXT, ARTIFACT_PATH)
        client.set_terminated(run_id)

    run = client.get_run(run_id)
    assert run.info.status == "FINISHED", "Run did not finish successfully"
    assert run.data.params["learning_rate"] == "0.001", "Parameter differs"
    assert run.data.metrics["validation_accuracy"] == 0.875, "Metric differs"
    with TemporaryDirectory() as directory:
        downloaded = client.download_artifacts(run_id, ARTIFACT_PATH, directory)
        assert Path(downloaded).read_text() == ARTIFACT_TEXT, "Artifact contents differ"

    print(json.dumps({"run_id": run_id, "status": run.info.status}))


if __name__ == "__main__":
    main()
