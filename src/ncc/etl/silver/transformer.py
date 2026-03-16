import json
import logging
import os
import polars as pl

from pathlib import Path

from ..base.base import BaseTransformer
from .calculations import *

from .dtype import get_mapper_categorical, get_unsigned_integer_type
from ..utils.utils import get_number_of_rows, get_number_of_columns
from .merge_dataset import merge_dataset, merge_submission_dataset

logger = logging.getLogger(__name__)

# FILE_NAME, "M" OR "W" OR "" (suffix), 'calculations.py'
CALCULATIONS_LIST = [
    #SECTION 1 BASICS
    ('Teams', ["M", "W"], get_teams),
    ('Seasons', ["M", "W"], get_seasons),
    ('NCAATourneySeeds', ["M", "W"], get_ncaatourneyseeds),
    ('RegularSeasonDetailedResults', ["M", "W"], get_regularseasondetailedresults),
    ('NCAATourneyDetailedResults', ["M", "W"], get_ncaatourneydetailedresults),
    # ('RegularSeasonCompactResults', ["M", "W"], get_regularseasoncompactresults),
    # ('NCAATourneyCompactResults', ["M", "W"], get_ncaatourneycompactresults),
    
    #UTILS
    ('GameCities', ["M", "W"], get_gamecities),
    ('Cities', [""], get_cities),
    
    #SUPPLEMENT
    ('TeamCoaches', ['M'], get_mteamcoaches),
    ('TeamConferences', ["M", "W"], get_teamconferences),
    
    #not used
    # ('ConferenceTourneyGames', ['M', 'W'], get_conferencetourneygames),
    # ('MasseyOrdinals', ['M', 'W'], get_massey_ordinals),
    # ('Conferences', [], get_conferences),
    # ('ConferenceTourneyGames', ['M', 'W'], get_conferencetourneygames),
    # ('SecondaryTourneyTeams', ['M', 'W'], get_secondarytourneyteams),
    # ('SecondaryTourneyCompactResults', ['M', 'W'], get_secondarytourneycompactresults),
    # ('TeamSpellings', ['M', 'W'], get_teamspellings),
    # ('NCAATourneySlots', ['M', 'W'], get_ncaatourneyslots),
    # ('NCAATourneySeedRoundSlots', ['M', 'W'], get_ncaatourneyseedroundslots),
]
CATEGORICAL_ENCODING_MAPPING = {
    #SECTION 1 BASICS
    'Teams': ['TeamName'],
    'NCAATourneySeeds': [],
    'Seasons': [],
    'RegularSeasonCompactResults': [],
    'NCAATourneyCompactResults': [],
    'RegularSeasonDetailedResults': [],
    'NCAATourneyDetailedResults': [],
    'GameCities': [],
    'Cities': ['City', 'State'],
    'TeamCoaches': [],
    "TeamConferences": ['ConfAbbrev']
}
    
class Transformer(BaseTransformer):
    _mapper_categorical_to_save: dict[str, dict[str, int]]
    _current_dataset_name: str
    _dataset_collection: dict[str, pl.DataFrame]
    
    def __init__(self):
        super().__init__()
        self._mapper_categorical_to_save = {}
        self._current_dataset_name = ""
        self._dataset_collection = {
            key: pl.DataFrame() for key, _, _ in CALCULATIONS_LIST
        }
    
    def data_quality_checks(self, df: pl.DataFrame) -> None:
        # calculate stats (number of nulls, number of unique values, min, max, mean) for each column and log them
        duplicated_rows = df.filter(pl.struct(['Season', 'DayNum', 'Gender', 'ID']).is_duplicated())
        
        if get_number_of_rows(duplicated_rows) > 0:
            logger.info(duplicated_rows.select(['Season', 'DayNum', 'Gender', 'ID']))
            raise ValueError(f"Data quality check failed: Found {get_number_of_rows(duplicated_rows)} duplicated rows based on Season, DayNum, Gender and ID!")
        
        list_of_record = []
        
        for col in df.columns:
            base_stat = {
                'column': col,
                'num_nulls': df.select(pl.col(col).is_null().sum()).item(),
                'num_unique': df.select(pl.col(col).n_unique()).item()
            }
            if df[col].dtype != pl.Utf8:
                base_stat.update({
                    "min_value": df.select(pl.col(col).min()).item(),
                    "max_value": df.select(pl.col(col).max()).item(),
                    "mean_value": df.select(pl.col(col).mean()).item()
                })
            else:
                base_stat.update({
                    "min_value": None,
                    "max_value": None,
                    "mean_value": None
                })
            list_of_record.append(base_stat)
            
        df_stats = pl.DataFrame(list_of_record)
        with pl.Config(
            tbl_rows=-1,  # Show all rows
            fmt_str_lengths=100,  # Increase string length display
            tbl_width_chars=1000  # Increase table width
        ):
            logger.info(f"Data quality checks for silver dataset:\n{df_stats.__repr__()}")
            
    def _downcast_categorical(self, df: pl.DataFrame, columns_to_encode: list[str]) -> pl.DataFrame:
        mapper_categorical = get_mapper_categorical(
            data=df, 
            columns_to_encode=columns_to_encode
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

    def concat_and_downcast(self, bronze_folder: str, category_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info(f"Processing data from {bronze_folder}")
        
        total_original_size = 0
        total_new_size = 0
        total_memory_usage = 0
        total_new_memory_usage = 0
        
        for dataset_name, gender_list, calculation_func in CALCULATIONS_LIST:
            try:
                logger.info(f"Processing dataset: {dataset_name}")
                self._current_dataset_name = dataset_name
                
                data = pl.concat(
                    [
                        calculation_func(
                            pl.read_parquet(Path(bronze_folder) / f"{gender}{dataset_name}.parquet"), 
                            gender
                        )
                        for gender in gender_list
                    ]
                )
                total_memory_usage += data.estimated_size()
                
                categorical_to_encode = CATEGORICAL_ENCODING_MAPPING[dataset_name]
                
                if len(categorical_to_encode) > 0:
                    logger.info(f"Downcasting categorical columns: {', '.join(categorical_to_encode)}")
                    data = self._downcast_categorical(data, columns_to_encode=categorical_to_encode)
                    
                total_new_memory_usage += data.estimated_size()
                
                # save mapping for categorical columns
                if self._mapper_categorical_to_save:
                    
                    with open(Path(category_folder) / f"{dataset_name}.json", 'w') as f:
                        json.dump(self._mapper_categorical_to_save, f, indent=4)

                    self._mapper_categorical_to_save = {}
                
                self._dataset_collection[dataset_name] = data
                
            except Exception as e:
                logger.error(f"Error loading data from {bronze_folder}: {e}")
                raise
    
        logger.info("")
        logger.info("")
        logger.info(f"Finished processing {len(CALCULATIONS_LIST)} datasets")
        logger.info(f"Total original size: {total_original_size/1024} kb")
        logger.info(f"Total new size: {total_new_size/1024} kb")
        logger.info(f"Total reduction: {(total_original_size - total_new_size)/1024} kb")
        logger.info(f"Total original memory usage: {total_memory_usage/1024} kb")
        logger.info(f"Total new memory usage: {total_new_memory_usage/1024} kb")
        logger.info(f"Total memory reduction: {(total_memory_usage - total_new_memory_usage)/1024} kb")
        
    def process_submission(self, bronze_folder: str, silver_folder: str, submission_file_name: str) -> None:
        logger.info("============================================================")
        logger.info("Processing submission data")
        logger.info("============================================================")

        silver_submission = (
            pl.read_parquet(
                os.path.join(bronze_folder, submission_file_name)
            )
            .select('ID')
            #get Season, lower_team_TeamID, upper_team_TeamID from ID
            .with_columns(
                pl.lit(136).cast(pl.UInt8).alias('DayNum'),
                pl.lit(136).cast(pl.UInt8).alias('DayNumFeat'),
                pl.col('ID').str.split('_').list.get(0).alias('Season').cast(pl.UInt16),
                pl.col('ID').str.split('_').list.get(1).alias('lower_team_TeamID').cast(pl.UInt16),
                pl.col('ID').str.split('_').list.get(2).alias('upper_team_TeamID').cast(pl.UInt16),
                pl.lit('inference').alias('train_stage'),
                pl.lit('NCAA').alias('SeasonType').cast(pl.Utf8),
                *[
                    pl.lit(None).alias(f'{team}_{col}').cast(pl.Int16) 
                    for col in (
                        [
                            "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", 
                            "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
                            "Score", "NumOT"
                        ] + NEW_MATCH_INT_COLUMNS
                    )
                    for team in ['lower', 'upper']
                ],
                *[
                    pl.lit(None).alias(f'{team}_{col}').cast(pl.Float32)
                    for col in NEW_MATCH_FLOAT_COLUMNS
                    for team in ['lower', 'upper']
                ],
                *[
                    pl.lit(None).alias('target').cast(pl.UInt8),
                ]
            )
        )
        starting_rows = get_number_of_rows(silver_submission)
        
        silver_submission = merge_submission_dataset(self._dataset_collection, silver_submission)
        
        self.data_quality_checks(silver_submission)
                
        logger.info(f"Final silver dataset has {get_number_of_rows(silver_submission)} rows and {get_number_of_columns(silver_submission)} columns.")
        
        #concatenating with original data
        silver_data = pl.read_parquet(Path(silver_folder) / "silver_dataset.parquet")
        
        if set(silver_data.columns) != set(silver_submission.columns):
            logger.info(f'Missing columns from submission: {set(silver_data.columns) - set(silver_submission.columns)}')
            logger.info(f'Missing columns from silver: {set(silver_submission.columns) - set(silver_data.columns)}')
        
        silver_submission = silver_submission.select(silver_data.schema.names())
        if get_number_of_rows(silver_submission) != starting_rows:
            logger.error(f"Number of rows changed after merging submission dataset: {starting_rows} -> {get_number_of_rows(silver_submission)}")
            raise ValueError("Number of rows changed after merging submission dataset!")
        
        if get_number_of_rows(silver_submission.select(pl.col('ID').unique())) != starting_rows:
            logger.error(f"ID changed: {starting_rows} -> {get_number_of_rows(silver_submission.select(pl.col('ID').unique()))}")
            raise ValueError("Number of unique IDs in submission changed!")
        
        try:
            appended_submission = (
                pl.concat([silver_data, silver_submission])
                .sort(['Season', 'Gender', 'DayNum', 'lower_team_TeamID', 'upper_team_TeamID'])
            )
        except Exception as e:
            logger.error(f"Error concatenating submission with silver dataset: {e}")
            logger.info([col for idx, col in enumerate(silver_submission.columns) if silver_data.dtypes[idx] != silver_submission.dtypes[idx]])
            raise e

        if get_number_of_rows(appended_submission.select(['ID', 'DayNum']).unique()) != get_number_of_rows(appended_submission):
            logger.error(f"Number of unique IDs in submission dataset does not match number of rows: {get_number_of_rows(appended_submission)} -> {get_number_of_rows(appended_submission.select(['ID', 'DayNum']).unique())}")
            raise ValueError("Number of unique IDs in submission dataset does not match number of rows!")

        appended_submission.write_parquet(
            os.path.join(
                silver_folder, submission_file_name
            )
        )
        logger.info('Saved silver submission dataset')
        
        
    def process(self, bronze_folder: str, silver_folder: str, category_folder: str) -> None:
        """Process raw data and return processed DataFrame"""
        logger.info("============================================================")
        logger.info(f"Processing data from {bronze_folder}")
        logger.info("============================================================")
        
        self.concat_and_downcast(bronze_folder, category_folder)
        
        for dataset_name, df in self._dataset_collection.items():
            logger.info(
                "Concatenated dataset: {dataset_name} with {num_rows} rows and {num_cols} columns".format(
                    dataset_name=dataset_name,
                    num_rows=get_number_of_rows(df),
                    num_cols=get_number_of_columns(df)
                )
            )
        
        silver_dataset = merge_dataset(self._dataset_collection)
        
        if os.environ['PROJECT_STAGE'] == 'stage_1':
            logger.info("Project stage is stage_1 - assigning train_stage based on Season and DayNum for stage_1")
            silver_dataset = silver_dataset.with_columns(
                (
                    pl.when(
                        (pl.col('Season')>=2022) & (pl.col('Season')<=2025) & 
                        #https://www.kaggle.com/competitions/march-machine-learning-mania-2026/discussion/679553
                        (pl.col('DayNum')>=136) & 
                        (pl.col('SeasonType') == 'NCAA')
                    )
                    .then(pl.lit('test'))
                    .when(
                        (pl.col('Season')<=2021) & 
                        (pl.col('DayNum')>=136) & 
                        (pl.col('SeasonType') == 'NCAA')
                    )
                    .then(pl.lit('train'))
                    .otherwise(pl.lit('__skip__'))
                    .alias('train_stage')
                )
            )
            
        elif os.environ['PROJECT_STAGE'] == 'stage_2':
            pass
        
        else:
            raise ValueError(f"Invalid PROJECT_STAGE: {os.environ['PROJECT_STAGE']}")
        
        self.data_quality_checks(silver_dataset)
        
        # add target
        if silver_dataset['target'].is_null().any():
            raise ValueError("Target column contains null values. Please check the target creation logic.")
                
        logger.info(f"Final silver dataset has {get_number_of_rows(silver_dataset)} rows and {get_number_of_columns(silver_dataset)} columns.")
        silver_dataset.write_parquet(Path(silver_folder) / "silver_dataset.parquet")