import logging
from pathlib import Path
import polars as pl

from ..base.base import BaseIngestion

logger = logging.getLogger(__name__)

class Ingestion(BaseIngestion):
    def _load(self, path: str) -> pl.DataFrame:
        """Load raw data from source"""
        return pl.read_csv(path)
    
    def _save(self, df: pl.DataFrame, path: str) -> None:
        """Save processed data to destination"""
        df.write_parquet(path)
        
    def process(self, raw_folder: str, bronze_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info(f"Processing data from {raw_folder}")
        
        raw_folder_path = Path(raw_folder)
        
        for file in raw_folder_path.glob("*.csv"):
            
            original_size = file.stat().st_size
            df = self._load(str(file))
            
            # save raw data to destination
            try:
                save_path = Path(bronze_folder) / file.with_suffix(".parquet").name
                self._save(
                    df, 
                    str(save_path)
                )
                new_size = save_path.stat().st_size
                logger.info(f"Saved {file.name} to {save_path.name} ({(1-new_size/original_size)*100:.2f}% size change)")
                
            except Exception as e:
                logger.error(f"Error saving data to {bronze_folder}: {e}")
                raise