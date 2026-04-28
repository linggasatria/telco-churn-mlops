from src.data.data_loader import DataLoader
from src.data.data_processor import DataProcessor
from src.models.trainer import ModelTrainer
from src.utils.config import config

from sklearn.model_selection import train_test_split


def run_training():
    print("🚀 START TRAINING")

    # LOAD DATA
    loader = DataLoader()
    df = loader.load_data()

    if not loader.validate_data(df):
        raise ValueError("Data validation failed")

    # PREPROCESS
    processor = DataProcessor()
    X, y = processor.fit_transform(df)

    # SPLIT
    test_size = config.get("train.test_size", 0.2)
    random_state = config.get("train.random_state", 42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # TRAIN
    trainer = ModelTrainer(
        experiment_name=config.get("mlflow.experiment_name")
    )

    trainer.train_all_models(X_train, y_train, X_test, y_test)

    print("✅ TRAINING DONE")