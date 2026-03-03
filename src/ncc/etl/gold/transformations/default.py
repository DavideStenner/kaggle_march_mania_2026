import logging
import polars as pl
from .base import BaseGoldTransformation, FeatureDict

logger = logging.getLogger(__name__)

CATEGORICAL_LIST = ['Gender', 'City', 'State', "upper_team_ConfAbbrev", "lower_team_ConfAbbrev"]
FEATURE_LIST = [
    "DayNum", "Gender", 
    "lower_FGM", "lower_FGA", "lower_FGM3", "lower_FGA3", "lower_FTM", "lower_FTA", "lower_OR", 
    "lower_DR", "lower_Ast", "lower_TO", "lower_Stl", "lower_Blk", "lower_PF", "lower_Score", "upper_FGM", 
    "upper_FGA", "upper_FGM3", "upper_FGA3", "upper_FTM", "upper_FTA", "upper_OR", "upper_DR", "upper_Ast", 
    "upper_TO", "upper_Stl", "upper_Blk", "upper_PF", "upper_team_NumRegularSeasonCoaches", 
    "upper_team_RegularCoachChangeDayNum", "upper_team_NumCoachesPerSeason_PrevSeason", "upper_team_ConsecutiveSeasons_PrevSeason", 
    "lower_team_NumRegularSeasonCoaches", "lower_team_RegularCoachChangeDayNum", "lower_team_NumCoachesPerSeason_PrevSeason", 
    "lower_team_ConsecutiveSeasons_PrevSeason", "GameWeekday", "GameMonth", 
    "City", "State", "upper_team_ConfAbbrev", "lower_team_ConfAbbrev",
]

class DefaultTransformation(BaseGoldTransformation):
    """Default transformation - passes data through with minimal changes"""
    
    def engineer_features(self, df: pl.DataFrame) -> pl.DataFrame:
        logger.info("Applying default feature engineering (passthrough)")
        return df
    
    def select_features(self, df: pl.DataFrame) -> pl.DataFrame:
        logger.info("Applying default feature selection (all features)")
        return df.select(FEATURE_LIST + ['target', 'ID', 'fold_info'])
    
    def process(self, df: pl.DataFrame) -> tuple[pl.DataFrame, FeatureDict]:
        logger.info("Processing data with default transformation")
        df = self.engineer_features(df)
        df = self.select_features(df)
        
        return df, {'feature_list': FEATURE_LIST, 'categorical_list': CATEGORICAL_LIST, 'target_list': ['target'], 'index_col': 'ID', 'fold_col': 'fold_info'}