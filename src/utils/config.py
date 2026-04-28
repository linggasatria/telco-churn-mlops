import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from src.utils.logger import default_logger as logger


class Config:
    """Configuration manager"""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager

        Args:
            config_path: Optional path to configuration file
        """
        # Dapatkan root project ('handson') dari lokasi file ini
        ROOT_DIR = Path(__file__).resolve().parents[2]
        default_config_path = ROOT_DIR / "config" / "config.yaml"

        self.config_path = Path(config_path) if config_path else default_config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            logger.info(f"Loading configuration from {self.config_path}")
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info("Configuration loaded successfully")
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value with dot-notation support.

        Supports nested keys using dot separator, e.g.:
            config.get('mlflow.tracking_uri')
            config.get('model_params.random_forest')

        Args:
            key: Configuration key (supports dot notation for nested keys)
            default: Default value if key not found

        Returns:
            Configuration value
        """
        try:
            keys = key.split('.')
            value = self.config

            for k in keys:
                if isinstance(value, dict):
                    value = value.get(k)
                else:
                    return default

                if value is None:
                    return default

            return value

        except Exception as e:
            logger.error(f"Error getting config key '{key}': {e}")
            return default

    def get_all(self) -> Dict[str, Any]:
        """Return entire config dictionary"""
        return self.config


# Create default configuration instance
config = Config()