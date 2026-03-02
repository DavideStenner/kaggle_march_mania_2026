import logging
import polars as pl
from .base import BaseGoldTransformation, FeatureDict

logger = logging.getLogger(__name__)

FEATURE_LIST = [
    'DayNum', 'WFGM', 'WFGA', 'WFGM3',  'WFGA3', 'WFTM', 'WFTA',
    'WOR', 'WDR', 'WAst', 'WTO', 'WStl', 'WBlk',
    'WPF', 'LFGM', 'LFGA', 'LFGM3',
    'LFGA3', 'LFTM', 'LFTA', 'LOR',
    'LDR', 'LAst', 'LTO', 'LStl',
    'LBlk', 'LPF', 'Gender', 'WNumRegularSeasonCoaches',
    'WRegularCoachChangeDayNum', 'WNumCoachesPerSeason_PrevSeason',
    'WConsecutiveSeasons_PrevSeason', 'LNumRegularSeasonCoaches',
    'LRegularCoachChangeDayNum', 'LNumCoachesPerSeason_PrevSeason',
    'LConsecutiveSeasons_PrevSeason', 'GameWeekday',
    'GameMonth', 'City', 'State', 'WConfAbbrev', 'LConfAbbrev'
]

class DefaultTransformation(BaseGoldTransformation):
    """Default transformation - passes data through with minimal changes"""
    
    def engineer_features(self, df: pl.DataFrame) -> pl.DataFrame:
        logger.info("Applying default feature engineering (passthrough)")
        return df
    
    def select_features(self, df: pl.DataFrame) -> pl.DataFrame:
        logger.info("Applying default feature selection (all features)")
        return df
    
    def process(self, df: pl.DataFrame) -> tuple[pl.DataFrame, FeatureDict]:
        logger.info("Processing data with default transformation")
        df = self.engineer_features(df)
        df = self.select_features(df)
        
        return df, {'feature_list': FEATURE_LIST, 'target_list': ['target'], 'index_col': 'ID'}