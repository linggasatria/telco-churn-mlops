from contextlib import asynccontextmanager
from datetime import datetime, timezone

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.api.schema import (
    CustomerData,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from src.data.data_processor import DataProcessor
from src.utils.config import config
from src.utils.logger import default_logger as logger
from src.utils.mlflow_helper import get_best_model_uri


# =========================
# LIFESPAN
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        logger.info("Loading model from MLflow")

        tracking_uri = config.get("mlflow.tracking_uri")
        mlflow.set_tracking_uri(tracking_uri)

        # (biar fleksibel)
        metric = config.get("serving.metric", "f1")

        #  auto best model
        model_uri = get_best_model_uri(metric=metric)

        app.state.model = mlflow.pyfunc.load_model(model_uri)

        logger.info(f" Model loaded: {model_uri}")

        # =========================
        # LOAD PREPROCESSOR
        # =========================
        app.state.preprocessor = DataProcessor()
        app.state.preprocessor.load_preprocessors()

        app.state.model_loaded = True
        app.state.preprocessor_loaded = True

    except Exception as e:
        logger.error(f"Startup failed: {e}")
        app.state.model_loaded = False
        app.state.preprocessor_loaded = False

    yield

    logger.info("Shutting down")
    app.state.model = None
    app.state.preprocessor = None


# =========================
# APP INIT
# =========================
app = FastAPI(
    title="Telco Churn Prediction API",
    description="MLflow-based Churn Prediction API",
    version="2.0.0",
    lifespan=lifespan,
)


# =========================
# GLOBAL EXCEPTION
# =========================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )


# =========================
# ROOT
# =========================
@app.get("/", tags=["General"])
async def root():
    return {
        "message": "Telco Churn Prediction API (MLflow)",
        "docs": "/docs",
        "health": "/health",
    }


# =========================
# HEALTH
# =========================
@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check(request: Request):
    return HealthResponse(
        status="healthy" if request.app.state.model_loaded else "degraded",
        model_loaded=getattr(request.app.state, "model_loaded", False),
        preprocessor_loaded=getattr(request.app.state, "preprocessor_loaded", False),
    )


# =========================
# PREDICT
# =========================
@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: Request, payload: CustomerData):

    if not getattr(request.app.state, "model_loaded", False):
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        model = request.app.state.model
        preprocessor = request.app.state.preprocessor

        logger.info(f"Prediction request: {payload.customerID}")

        # pydantic v1/v2 compatible
        try:
            data = pd.DataFrame([payload.model_dump()])
        except AttributeError:
            data = pd.DataFrame([payload.dict()])

        processed_data = preprocessor.preprocess(data, training=False)

        # =========================
        # 🔥 SAFE PREDICTION HANDLING
        # =========================
        try:
            # coba probability dulu
            probs = model.predict_proba(processed_data)
            churn_probability = float(probs[:, 1][0])
        except Exception:
            # fallback kalau tidak ada predict_proba
            preds = model.predict(processed_data)
            churn_probability = float(preds[0])

        threshold = config.get("prediction.threshold", 0.5)
        churn_prediction = churn_probability >= threshold

        logger.info(
            f"Prediction: prob={churn_probability:.4f}, churn={churn_prediction}"
        )

        return PredictionResponse(
            customerID=payload.customerID,
            churn_probability=churn_probability,
            churn_prediction=churn_prediction,
            prediction_timestamp=datetime.now(timezone.utc).isoformat(),
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


# =========================
# MODEL INFO
# =========================
@app.get("/api/v1/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    return ModelInfoResponse(
        model_type="MLflow Model",
        model_params={},
        source="MLflow Registry (Production)",
    )


# =========================
# MLFLOW METRICS
# =========================
@app.get("/api/v1/metrics", response_model=MetricsResponse, tags=["Model"])
async def get_metrics():

    try:
        tracking_uri = config.get("mlflow.tracking_uri")
        experiment_name = config.get("mlflow.experiment_name")

        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.tracking.MlflowClient()

        experiment = client.get_experiment_by_name(experiment_name)

        if experiment is None:
            raise HTTPException(status_code=404, detail="Experiment not found")

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.f1 DESC"],
            max_results=1,
        )

        if not runs:
            return MetricsResponse(
                experiment_name=experiment_name,
                best_run_id=None,
                metrics=None,
            )

        best_run = runs[0]

        return MetricsResponse(
            experiment_name=experiment_name,
            best_run_id=best_run.info.run_id,
            metrics=best_run.data.metrics,
        )

    except Exception as e:
        logger.error(f"MLflow error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch metrics")