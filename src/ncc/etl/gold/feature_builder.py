import json
import logging
import os
import polars as pl

from pathlib import Path

from ncc.etl.gold.transformations.base import BaseGoldTransformation, FeatureDict

from ..base.base import BaseFeatureBuilder
from ..utils.utils import get_data_stats, get_number_of_rows, get_number_of_columns
from .selector import GoldTransformationSelector
from .kfold import FoldCreator

logger = logging.getLogger(__name__)

class FeatureBuilder(BaseFeatureBuilder):
    
    def __init__(self):
        super().__init__()

    def add_fold(self, silver_dataset: pl.DataFrame, fold_column: str, num_fold: int, embargo: int) -> pl.DataFrame:
        logger.info(f"Adding fold using '{fold_column}' with {num_fold} folds and embargo of {embargo}.")
        return FoldCreator.create_fold(data=silver_dataset, time_col=fold_column, embargo=embargo, num_fold=num_fold)
    
    def check_no_string(self, df: pl.DataFrame, feature_list: list[str]) -> None:
        string_columns = [col for col in feature_list if df.schema[col] == pl.Utf8]
        if string_columns:
            raise ValueError(f"DataFrame contains string columns: {string_columns}. Please encode them before proceeding.")
    
    def no_infinite_values(self, df: pl.DataFrame, feature_list: list[str]) -> None:
        for col in feature_list:
            if df[col].dtype in [pl.Float32, pl.Float64]:
                if df[col].is_infinite().any():
                    raise ValueError(f"DataFrame contains infinite values in column: {col}. Please handle them before proceeding.")
                
    def check_data_quality(self, df: pl.DataFrame, feature_dict: FeatureDict) -> None:
        self.check_no_string(df, feature_dict['feature_list'])
        self.no_infinite_values(df, feature_dict['feature_list'])
        
    def process_submission(self, silver_folder: str, gold_folder: str, submission_file_name: str, strategy: str) -> None:
        """Process raw data for submission and return processed DataFrame"""
        logger.info("============================================================")
        logger.info(f"Processing submission data with strategy: {strategy}")
        logger.info("============================================================")
        
        silver_dataset = pl.read_parquet(os.path.join(silver_folder, submission_file_name))
        starting_rows = get_number_of_rows(silver_dataset)
        
        logger.info(f"Silver dataset has {starting_rows} rows and {get_number_of_columns(silver_dataset)} columns.")
        
        transformation_strategy: BaseGoldTransformation = GoldTransformationSelector.get(strategy)
        
        gold_dataset, feature_dict = transformation_strategy.process(silver_dataset, inference=True)
        
        if get_number_of_rows(gold_dataset) != starting_rows:
            logger.error(f"Number of rows changed after processing submission dataset: {starting_rows} -> {get_number_of_rows(gold_dataset)}")
            raise ValueError("Number of rows changed after processing submission dataset!")

        gold_dataset = gold_dataset.filter(pl.col('train_stage')=='inference')

        self.check_data_quality(gold_dataset, feature_dict)

        get_data_stats(gold_dataset, feature_dict['feature_list'], "gold")
        
        logger.info(f"Gold dataset has {get_number_of_rows(gold_dataset)} rows and {get_number_of_columns(gold_dataset)} columns.")
        
        gold_dataset.write_parquet(Path(gold_folder) / submission_file_name)
            
    def process(self, silver_folder: str, gold_folder: str, strategy: str, num_fold: int, embargo: int) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info("============================================================")
        logger.info(f"Processing data with strategy: {strategy}")
        logger.info("============================================================")
        
        silver_dataset = pl.read_parquet(Path(silver_folder) / "silver_dataset.parquet")
        
        logger.info(f"Silver dataset has {get_number_of_rows(silver_dataset)} rows and {get_number_of_columns(silver_dataset)} columns.")
        silver_dataset = self.add_fold(silver_dataset, fold_column="Season", num_fold=num_fold, embargo=embargo)
        
        transformation_strategy: BaseGoldTransformation = GoldTransformationSelector.get(strategy)
        
        gold_dataset, feature_dict = transformation_strategy.process(silver_dataset, inference=False)
        
        self.check_data_quality(gold_dataset, feature_dict)
        
        get_data_stats(gold_dataset, feature_dict['feature_list'], "gold")

        logger.info(f"Gold dataset has {get_number_of_rows(gold_dataset)} rows and {get_number_of_columns(gold_dataset)} columns.")
        
        gold_dataset.write_parquet(Path(gold_folder) / "gold_dataset.parquet")
        
        #save feature dict
        with open(Path(gold_folder) / "feature_dict.json", "w") as f:
            json.dump(feature_dict, f, indent=4)