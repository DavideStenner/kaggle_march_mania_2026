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
        file_list = list(raw_folder_path.glob("*.csv"))
        
        logger.info(f"Found {len(file_list)} files in {raw_folder}")
        
        total_original_size = sum(file.stat().st_size for file in file_list)
        logger.info(f"Total original size: {total_original_size/1024:.2f} KB")
        
        for file in file_list:
            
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
                # log size change in kb
                logger.info(f"Saved {file.stem} - ({(original_size-new_size)/1024:.2f} KB) reduction")
                
            except Exception as e:
                logger.error(f"Error saving data to {bronze_folder}: {e}")
                raise
        
        total_new_size = sum((Path(bronze_folder) / file.with_suffix(".parquet").name).stat().st_size for file in file_list)
        
        logger.info("")
        logger.info("")
        logger.info(f"Finished processing {len(file_list)} files")
        logger.info(f"Total new size: {total_new_size/1024:.2f} KB")
        logger.info(f"Total reduction: {(total_original_size-total_new_size)/1024:.2f} KB")