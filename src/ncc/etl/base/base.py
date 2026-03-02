from abc import ABC, abstractmethod

import polars as pl

class BaseIngestion(ABC):
    @abstractmethod
    def _load(self, path: str) -> pl.DataFrame:
        """Load raw data from source"""
        pass
    
    @abstractmethod
    def _save(self, df: pl.DataFrame, path: str) -> None:
        """Save processed data to destination"""
        pass
    
class BaseTransformer(ABC):
    @abstractmethod
    def process(self, bronze_folder: str, silver_folder: str, category_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        pass

class BaseFeatureBuilder(ABC):
    @abstractmethod
    def process(self, silver_folder: str, gold_folder: str, strategy: str, *args, **kwargs) -> None:
        """Process raw data and return processed DataFrame"""
        pass