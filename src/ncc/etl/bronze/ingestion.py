import logging
import polars as pl

from ..base.ingestion import BaseIngestion

logger = logging.getLogger(__name__)

class Ingestion(BaseIngestion):
    def _load(self, path: str) -> pl.DataFrame:
        """Load raw data from source"""
        return pl.read_csv(path)
    
    def _save(self, df: pl.DataFrame, path: str) -> None:
        """Save processed data to destination"""
        df.write_csv(path)
        
    def process(self, path: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info(f"Processing data from {path}")
        
        # load raw data from source
        try:
            df = self._load(path)
            
        except Exception as e:
            logger.error(f"Error loading data from {path}: {e}")
            raise
            
        # save raw data to destination
        try:
            self._save(df, path)
            
        except Exception as e:
            logger.error(f"Error saving data to {path}: {e}")
            raise