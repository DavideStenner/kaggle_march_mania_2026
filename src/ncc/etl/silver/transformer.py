import json
import logging
import polars as pl

from pathlib import Path

from ..base.base import BaseTransformer
from .calculations import (
    get_cities, get_mconferencetourneygames, 
    get_mgamecities, identify_calculations
)
from .dtype import get_mapper_categorical, get_unsigned_integer_type

logger = logging.getLogger(__name__)

# FILE_NAME = 'calculations.py'
CALCULATIONS_DICT = {
    'Cities': get_cities,
    'Conferences': identify_calculations,
    'MConferenceTourneyGames': get_mconferencetourneygames,
    'MGameCities': get_mgamecities
}
SKIP_CATEGORICAL_MAPPING = {
    'Conferences': ['ConfAbbrev', 'Description'],
    'MConferenceTourneyGames': ['ConfAbbrev']
}
class Transformer(BaseTransformer):
    _mapper_categorical_to_save: dict[str, dict[str, int]]
    _current_dataset_name: str
    
    def __init__(self):
        super().__init__()
        self._mapper_categorical_to_save = {}
        self._current_dataset_name = ""
        
    def _load(self, path: str) -> pl.DataFrame:
        """Load raw data from source"""
        return pl.read_parquet(path)
    
    def _save(self, df: pl.DataFrame, path: str) -> None:
        """Save processed data to destination"""
        df.write_parquet(path)
    
    def _downcast_categorical(self, df: pl.DataFrame) -> pl.DataFrame:
        mapper_categorical = get_mapper_categorical(
            data=df, 
            exclude_columns=SKIP_CATEGORICAL_MAPPING.get(self._current_dataset_name, [])
        )
        
        if not mapper_categorical:
            return df
        
        self._mapper_categorical_to_save = mapper_categorical
        
        for col, mapping_dict in mapper_categorical.items():
            number_different_cat_values = len(mapping_dict.values())
            
            type_unsigned_integer = get_unsigned_integer_type(number_different_cat_values)
            
            df = df.with_columns(
                pl.col(col)
                .replace(mapping_dict, default=None)
                .cast(type_unsigned_integer)
            )
            
        return df

    def _downcast(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self._downcast_categorical(df)
        
        return df
    
    def _clean(self, df: pl.DataFrame) -> pl.DataFrame:
        return df
    
    def process(self, bronze_folder: str, silver_folder: str, category_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info(f"Processing data from {bronze_folder}")
        
        total_original_size = 0
        total_new_size = 0
        total_memory_usage = 0
        total_new_memory_usage = 0
        
        for dataset_name, calculation_func in CALCULATIONS_DICT.items():
            logger.info(f"Processing dataset: {dataset_name}")
            self._current_dataset_name = dataset_name
            
            path_data = Path(bronze_folder) / f"{dataset_name}.parquet"
            
            total_original_size += path_data.stat().st_size

            try:
                df = self._load(f"{bronze_folder}/{dataset_name}.parquet")
                total_memory_usage += df.estimated_size()
                
                df = calculation_func(df)
                df = self._downcast(df)
                df = self._clean(df)
                
                total_new_memory_usage += df.estimated_size()
                self._save(df, f"{silver_folder}/{dataset_name}.parquet")
                
                total_new_size += (Path(silver_folder) / f"{dataset_name}.parquet").stat().st_size

                # save mapping for categorical columns
                if self._mapper_categorical_to_save:
                    
                    with open(Path(category_folder) / f"{dataset_name}.json", 'w') as f:
                        json.dump(self._mapper_categorical_to_save, f, indent=4)

                    self._mapper_categorical_to_save = {}
                    
            except Exception as e:
                logger.error(f"Error loading data from {bronze_folder}: {e}")
                raise
            
        logger.info("")
        logger.info("")
        logger.info(f"Finished processing {len(CALCULATIONS_DICT)} datasets")
        logger.info(f"Total original size: {total_original_size/1024} kb")
        logger.info(f"Total new size: {total_new_size/1024} kb")
        logger.info(f"Total reduction: {(total_original_size - total_new_size)/1024} kb")
        logger.info(f"Total original memory usage: {total_memory_usage/1024} kb")
        logger.info(f"Total new memory usage: {total_new_memory_usage/1024} kb")
        logger.info(f"Total memory reduction: {(total_memory_usage - total_new_memory_usage)/1024} kb")