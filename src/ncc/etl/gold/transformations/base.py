import polars as pl
from abc import ABC, abstractmethod
from typing import TypedDict

class FeatureDict(TypedDict):
    feature_list: list[str]
    categorical_list: list[str]
    numerical_list: list[str]
    target_list: list[str]
    index_col_list: list[str]
    fold_col: str
    
class BaseGoldTransformation(ABC):
    """Base class for gold layer transformations"""
    
    @abstractmethod
    def engineer_features(self, df: pl.DataFrame, *args, **kwargs) -> pl.DataFrame:
        """Apply feature engineering"""
        pass
    
    @abstractmethod
    def select_features(self, df: pl.DataFrame, *args, **kwargs) -> pl.DataFrame:
        """Select final features"""
        pass
    
    @abstractmethod
    def process(self, df: pl.DataFrame, *args, **kwargs) -> tuple[pl.DataFrame, FeatureDict]:
        """Process raw data and return processed DataFrame"""
        pass