from pydantic import BaseModel, Field
from typing import Optional, Dict


# =========================
# REQUEST
# =========================
class CustomerData(BaseModel):
    """Customer data input schema"""
    customerID: str = Field(..., description="Customer ID")
    gender: str = Field(..., description="Customer gender")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="Whether customer is senior citizen")
    Partner: str = Field(..., description="Whether customer has partner")
    Dependents: str = Field(..., description="Whether customer has dependents")
    tenure: int = Field(..., ge=0, description="Number of months customer has stayed")
    PhoneService: str = Field(..., description="Whether customer has phone service")
    MultipleLines: str = Field(..., description="Whether customer has multiple lines")
    InternetService: str = Field(..., description="Customer's internet service provider")
    OnlineSecurity: str = Field(..., description="Whether customer has online security")
    OnlineBackup: str = Field(..., description="Whether customer has online backup")
    DeviceProtection: str = Field(..., description="Whether customer has device protection")
    TechSupport: str = Field(..., description="Whether customer has tech support")
    StreamingTV: str = Field(..., description="Whether customer has streaming TV")
    StreamingMovies: str = Field(..., description="Whether customer has streaming movies")
    Contract: str = Field(..., description="Contract term")
    PaperlessBilling: str = Field(..., description="Whether customer has paperless billing")
    PaymentMethod: str = Field(..., description="Customer's payment method")
    MonthlyCharges: float = Field(..., gt=0, description="Monthly charges")
    TotalCharges: float = Field(..., ge=0, description="Total charges")

    # Pydantic v2: pakai model_config + json_schema_extra
    # Pydantic v1: pakai class Config + schema_extra
    model_config = {
        "json_schema_extra": {
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 358.20
            }
        }
    }


# =========================
# RESPONSE
# =========================
class PredictionResponse(BaseModel):
    """Prediction response schema"""
    customerID: str = Field(..., description="Customer ID")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: bool = Field(..., description="Churn prediction (True/False)")
    prediction_timestamp: str = Field(..., description="Timestamp of prediction (ISO 8601)")


class HealthResponse(BaseModel):
    """Health check response schema"""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    preprocessor_loaded: bool = Field(..., description="Whether preprocessor is loaded")


class ModelInfoResponse(BaseModel):
    """Model information response schema"""
    model_type: str = Field(..., description="Model class name")
    model_params: Dict = Field(..., description="Model hyperparameters")
    source: str = Field(..., description="Model source path")


class MetricsResponse(BaseModel):
    """MLflow experiment metrics response schema"""
    experiment_name: str = Field(..., description="MLflow experiment name")
    best_run_id: Optional[str] = Field(None, description="Best run ID")
    metrics: Optional[Dict] = Field(None, description="Best run metrics")