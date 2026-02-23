import logging
import polars as pl

from ..base.ingestion import BaseTransformer

logger = logging.getLogger(__name__)

class Transformer(BaseTransformer):       
    def _load(self, path: str) -> pl.DataFrame:
        """Load raw data from source"""
        return pl.read_csv(path)
    
    def _save(self, df: pl.DataFrame, path: str) -> None:
        """Save processed data to destination"""
        df.write_csv(path)
    
    def _downcast(self, df: pl.DataFrame) -> pl.DataFrame:
        return df
    
    def _clean(self, df: pl.DataFrame) -> pl.DataFrame:
        return df
    
    def process(self, bronze_folder: str, silver_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info(f"Processing data from {bronze_folder}")
        
        # load raw data from source
        try:
            df = self._load(bronze_folder)
            
        except Exception as e:
            logger.error(f"Error loading data from {bronze_folder}: {e}")
            raise
            
        # save raw data to destination
        try:
            df = self._downcast(df)
            self._save(df, silver_folder)
            
        except Exception as e:
            logger.error(f"Error saving data to {silver_folder}: {e}")
            raise