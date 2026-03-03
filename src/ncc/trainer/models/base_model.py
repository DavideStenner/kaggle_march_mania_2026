import polars as pl

from abc import ABC, abstractmethod
from typing import Any

from ...etl.gold.transformations.base import FeatureDict

class BaseModel(ABC):
    feature_dict: FeatureDict
    n_fold: int
    n_round: int
    params: dict
    experiment_path: str
    log_evaluation: int
    progress_list: list[dict]
    model_list: list[Any]
    
    @abstractmethod
    def train(self, *args, **kwargs) -> None: 
        pass
    
    @abstractmethod
    def save_model(self, *args, **kwargs) -> None: 
        pass
    
    @abstractmethod
    def get_feature_importance(self, *args, **kwargs) -> pl.DataFrame: 
        pass
    
    @abstractmethod
    def get_iteration_scores(self, *args, **kwargs) -> pl.DataFrame: 
        pass