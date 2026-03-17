import os
import pickle

import numpy as np
import polars as pl

from abc import ABC, abstractmethod
from typing import Any, ClassVar
from numpy.typing import NDArray

from ...etl.gold.transformations.base import FeatureDict

class BaseModel(ABC):
    feature_dict: FeatureDict
    n_fold: int
    n_round: int
    params: dict
    experiment_path: str
    log_evaluation: int
    progress_list: list[dict]
    #kfold train
    model_list: list[Any]
    #single trained on all
    model_all: Any
    MODEL_NAME: ClassVar[str]

    @abstractmethod
    def train(self, *args, **kwargs) -> None: 
        pass
    
    @abstractmethod
    def train_full(self, *args, **kwargs) -> None:
        pass
    
    @abstractmethod
    def predict(self, data: pl.DataFrame, model: Any, num_iteration: int) -> NDArray[np.float64]:
        pass

    @abstractmethod
    def get_feature_importance(self, *args, **kwargs) -> pl.DataFrame: 
        pass
    
    @abstractmethod
    def has_iteration_scores(self) -> bool:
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
            
    @classmethod
    def load_model(cls, experiment_path: str) -> 'BaseModel':
        with open(
            os.path.join(
                experiment_path,
                'models', cls.MODEL_NAME,
                f'{cls.MODEL_NAME}.pkl'
            ), 'rb'
        ) as f:
            model = pickle.load(f)

        return model