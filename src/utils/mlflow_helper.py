import mlflow
from src.utils.config import config
from src.utils.logger import default_logger as logger


def get_best_model_uri(metric: str = "f1") -> str:
    """
    Ambil model terbaik dari MLflow berdasarkan metric
    """

    tracking_uri = config.get("mlflow.tracking_uri")
    experiment_name = config.get("mlflow.experiment_name")

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        raise Exception(f"Experiment {experiment_name} not found")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )

    if not runs:
        raise Exception("No runs found")

    best_run = runs[0]

    run_id = best_run.info.run_id
    model_type = best_run.data.tags.get("mlflow.runName")

    model_base_name = config.get("model.name", "telco_churn")
    model_name = f"{model_base_name}_{model_type}"

    model_uri = f"models:/{model_name}/Production"

    logger.info(f"Best model found: {model_name}")
    logger.info(f"Model URI: {model_uri}")

    return model_uri