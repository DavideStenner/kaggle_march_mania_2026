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
    
    def process(self, path: str) -> None:
        """Process raw data and return processed DataFrame"""
        # load raw data from source
        df = self._load(path)
        
        # save raw data to destination
        self._save(df, path)