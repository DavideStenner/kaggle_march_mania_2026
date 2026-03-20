import logging
import os
from typing import Dict, Type, Any

from ..trainer.models.udf_model import UDF_MODELS

from .models.base_model import BaseModel
from .models.lightgbm_model import LightGBMModel
from .models.xgboost_model import XgboostModel
from .models.catboost_model import CatBoostModel
from .models.logistic_model import LogisticRegressionModel

logger = logging.getLogger(__name__)


class ModelFactory:
    """Factory for creating model instances based on model name."""
    
    _registry: Dict[str, Type[BaseModel]] = {}
    
    @classmethod
    def register(cls, name: str, model_class: Type[BaseModel]) -> None:
        """
        Register a model class with a given name.
        
        Args:
            name: Model identifier (e.g., 'lightgbm', 'xgboost')
            model_class: Model class that inherits from BaseModel
        """
        if name in cls._registry:
            logger.warning(f"Model '{name}' is already registered. Overwriting.")
        cls._registry[name] = model_class
        logger.info(f"Registered model: {name}")
    
    @classmethod
    def get(cls, name: str, **kwargs: Any) -> BaseModel:
        """
        Get an instance of the registered model.
        
        Args:
            name: Model identifier
            **kwargs: Arguments to pass to model constructor
            
        Returns:
            Instance of the requested model
            
        Raises:
            ValueError: If model name is not registered
        """
        if name not in cls._registry:
            available = ', '.join(cls._registry.keys())
            raise ValueError(
                f"Model '{name}' not found in registry. "
                f"Available models: {available}"
            )
        
        model_class = cls._registry[name]
        logger.info(f"Creating model instance: {name}")
        return model_class(**kwargs)
    
    @classmethod
    def load_model(cls, name: str, experiment_path: str) -> BaseModel:
        """
        Load a saved model from disk.

        Args:
            name: Model identifier (e.g., 'lightgbm', 'xgboost')
            experiment_path: Path to the experiment directory

        Returns:
            Loaded model instance
        """
        if name not in cls._registry:
            available = ', '.join(cls._registry.keys())
            raise ValueError(
                f"Model '{name}' not found in registry. "
                f"Available models: {available}"
            )
        model_class = cls._registry[name]
        logger.info(f"Loading model from disk: {name}")
        return model_class.load_model(experiment_path)

    @classmethod
    def list_models(cls) -> list[str]:
        """Return list of registered model names."""
        return list(cls._registry.keys())


# Register default models
ModelFactory.register('lightgbm', LightGBMModel)
ModelFactory.register('xgboost', XgboostModel)
ModelFactory.register('catboost', CatBoostModel)
ModelFactory.register('logistic', LogisticRegressionModel)

if int(os.getenv("USE_UDF_MODEL", "0")) == 1:
    logger.info("USE_UDF_MODEL is set to true. Registering UDF models.")
    
    # Auto-register all dynamically generated UDF models
    for _name, _cls in UDF_MODELS.items():
        logger.info(f"Registering UDF model: {_name}")
        ModelFactory.register(_name, _cls)