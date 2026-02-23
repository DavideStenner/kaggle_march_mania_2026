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
    def _load(self, path: str) -> pl.DataFrame:
        """Load data from source"""
        pass

    @abstractmethod
    def _save(self, df: pl.DataFrame, path: str) -> None:
        """Save processed data to destination"""
        pass
    
    @abstractmethod
    def _downcast(self, df: pl.DataFrame) -> pl.DataFrame:
        """Downcast data types to optimize memory usage"""
        pass

    @abstractmethod
    def _clean(self, df: pl.DataFrame) -> pl.DataFrame:
        """Clean data"""
        pass

    @abstractmethod
    def process(self, bronze_folder: str, silver_folder: str, category_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        pass
