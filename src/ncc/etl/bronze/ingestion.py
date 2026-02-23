import logging
import polars as pl

from ..base.ingestion import BaseIngestion

logger = logging.getLogger(__name__)

class Ingestion(BaseIngestion):
    def _load(self, raw_folder: str) -> pl.DataFrame:
        """Load raw data from source"""
        return pl.read_csv(raw_folder)
    
    def _save(self, df: pl.DataFrame, bronze_folder: str) -> None:
        """Save processed data to destination"""
        df.write_parquet(bronze_folder)
        
    def process(self, raw_folder: str, bronze_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info(f"Processing data from {raw_folder}")
        
        # load raw data from source
        try:
            df = self._load(raw_folder)
            
        except Exception as e:
            logger.error(f"Error loading data from {raw_folder}: {e}")
            raise
            
        # save raw data to destination
        try:
            self._save(df, bronze_folder)
            
        except Exception as e:
            logger.error(f"Error saving data to {bronze_folder}: {e}")
            raise