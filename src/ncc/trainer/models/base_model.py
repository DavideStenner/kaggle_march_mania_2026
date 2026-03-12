import os
import pickle

import polars as pl

from abc import ABC, abstractmethod
from typing import Any, ClassVar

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
    MODEL_NAME: ClassVar[str]

    @abstractmethod
    def train(self, *args, **kwargs) -> None: 
        pass
    
    @abstractmethod
    def get_feature_importance(self, *args, **kwargs) -> pl.DataFrame: 
        pass
    
    @abstractmethod
    def get_iteration_scores(self, *args, **kwargs) -> pl.DataFrame: 
        pass
    
    def save_model(self) -> None:
        with open(
            os.path.join(
                self.experiment_path,
                'models', self.MODEL_NAME,
                f'{self.MODEL_NAME}.pkl'
            ),
            'wb'
        ) as f:
            
            pickle.dump(self, f)
            
    def load_model(self) -> 'BaseModel':
        with open(
            os.path.join(
                self.experiment_path,
                'models', self.MODEL_NAME,
                f'{self.MODEL_NAME}.pkl'
            ), 'rb'
        ) as f:
            model = pickle.load(f)
            
        return model