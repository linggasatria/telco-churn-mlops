import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Dict, Optional
from pathlib import Path
import joblib

from src.utils.logger import default_logger as logger
from src.utils.config import config


class DataProcessor:
    """Data preprocessing pipeline"""

    def __init__(self, preprocessing_path: Optional[str] = None):
        self.preprocessing_path = preprocessing_path or config.get(
            'preprocessing_path', 'models/preprocessing'
        )
        self.encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.trained = False
        logger.info("Initialized DataProcessor")

    def _prepare_preprocessing_path(self) -> None:
        Path(self.preprocessing_path).mkdir(parents=True, exist_ok=True)

    # =========================
    # TRAINING
    # =========================
    def fit_transform(
        self, df: pd.DataFrame, target_col: str = 'Churn'
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:

        try:
            logger.info("Starting fit_transform process")

            df = df.copy()

            # Handle TotalCharges
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'])

            X = df.drop(columns=['customerID', target_col], errors='ignore')
            y = df[target_col] if target_col in df.columns else None

            # Categorical
            categorical_cols = X.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                encoder = LabelEncoder()
                X[col] = encoder.fit_transform(X[col].astype(str))
                self.encoders[col] = encoder

            # Numerical
            numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
            X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])

            self.trained = True

            if y is not None:
                y = LabelEncoder().fit_transform(y)

            logger.info("fit_transform completed")
            return X, y

        except Exception as e:
            logger.error(f"Error in fit_transform: {e}")
            raise

    # =========================
    # INFERENCE
    # =========================
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.trained:
            raise ValueError("DataProcessor not fitted or loaded.")

        try:
            logger.info("Starting transform process")

            X = df.copy()

            # Remove ID
            if 'customerID' in X.columns:
                X = X.drop('customerID', axis=1)

            # Ensure all columns exist
            for col in self.encoders.keys():
                if col not in X.columns:
                    X[col] = "Unknown"

            # Handle TotalCharges
            X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
            X['TotalCharges'].fillna(X['MonthlyCharges'], inplace=True)

            # Encode categorical (safe transform)
            for col, encoder in self.encoders.items():
                X[col] = X[col].astype(str)

                # Handle unseen labels
                known_classes = set(encoder.classes_)
                X[col] = X[col].apply(lambda x: x if x in known_classes else encoder.classes_[0])

                X[col] = encoder.transform(X[col])

            # Scale numeric
            numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
            X[numerical_cols] = self.scaler.transform(X[numerical_cols])

            logger.info("Transform completed")
            return X

        except Exception as e:
            logger.error(f"Error in transform: {e}")
            raise

    # =========================
    # UNIFIED METHOD (dipakai di main.py)
    # =========================
    def preprocess(self, df: pd.DataFrame, training: bool = False):
        if training:
            return self.fit_transform(df)
        return self.transform(df)

    # =========================
    # SAVE / LOAD
    # =========================
    def save_preprocessors(self) -> None:
        try:
            self._prepare_preprocessing_path()

            joblib.dump(
                self.encoders,
                Path(self.preprocessing_path) / 'encoders.joblib'
            )

            joblib.dump(
                self.scaler,
                Path(self.preprocessing_path) / 'scaler.joblib'
            )

            logger.info("Preprocessors saved")

        except Exception as e:
            logger.error(f"Error saving preprocessors: {e}")
            raise

    def load_preprocessors(self) -> None:
        try:
            self.encoders = joblib.load(
                Path(self.preprocessing_path) / 'encoders.joblib'
            )

            self.scaler = joblib.load(
                Path(self.preprocessing_path) / 'scaler.joblib'
            )

            self.trained = True
            logger.info("Preprocessors loaded")

        except Exception as e:
            logger.error(f"Error loading preprocessors: {e}")
            raise