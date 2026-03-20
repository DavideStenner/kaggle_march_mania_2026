import logging
import polars as pl

from .base import BaseGoldTransformation, FeatureDict
from ....etl.utils.utils import get_number_of_rows
from ....etl.silver.calculations import NEW_MATCH_STATS_COLUMNS

logger = logging.getLogger(__name__)

CATEGORICAL_LIST = ['Gender', "upper_team_ConfAbbrev", "lower_team_ConfAbbrev"]
FEATURE_LIST = [
    "Gender", 'DayNumFeat',
    "upper_team_ConsecutiveSeasons_PrevSeason", "upper_team_ConfAbbrev",
    "upper_team_NumRegularSeasonCoaches", "upper_team_RegularCoachChangeDayNum", "upper_team_NumCoachesPerSeason_PrevSeason", 
    "lower_team_ConsecutiveSeasons_PrevSeason",  "lower_team_ConfAbbrev",
    "lower_team_NumRegularSeasonCoaches", "lower_team_RegularCoachChangeDayNum", "lower_team_NumCoachesPerSeason_PrevSeason", 
]
BASE_STAT_COLUMNS = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF", "Score"]
STAT_COLUMNS = BASE_STAT_COLUMNS + ["gapscore", "win", 'loose', 'NumOT'] + NEW_MATCH_STATS_COLUMNS
ROL_STAT_TO_DIFF = STAT_COLUMNS

FEATURE_LIST += (
    [f"upper_{stat}_rolmean_season" for stat in STAT_COLUMNS] + [f"lower_{stat}_rolmean_season" for stat in STAT_COLUMNS] +
    [f"{col}_rolmean_season_diff" for col in ROL_STAT_TO_DIFF] + ['Seed_diff', 'upper_team_Seed', 'lower_team_Seed'] + 
    ['Elo_diff', 'upper_team_elo', 'lower_team_elo']
)
INDEX_COL_LIST = ['lower_team_TeamID', 'upper_team_TeamID', 'ID']
NCAA_MIN_DAY_NUM, NCAA_MAX_DAY_NUM = 134, 154

#FIX I MUST CALCULATE RUNNING FIRST THEN TAKING OUT -> RUNNING STAT IS WRONG
class DefaultTransformation(BaseGoldTransformation):
    """Default transformation - passes data through with minimal changes"""

    def _team_season_elo(self, df: pl.DataFrame, inference: bool) -> pl.DataFrame:
        import polars as pl

        BASE_ELO = 1000
        ELO_WIDTH = 400
        K_FACTOR = 100


        def expected_result(elo_a, elo_b):
            return 1.0 / (1 + 10 ** ((elo_b - elo_a) / ELO_WIDTH))


        def update_elo(winner_elo, loser_elo):
            expected_win = expected_result(winner_elo, loser_elo)
            change = K_FACTOR * (1 - expected_win)
            return winner_elo + change, loser_elo - change
        
        
        logger.info('Calculating elo stats')
        starting_columns = df.schema.names()
        starting_rows = get_number_of_rows(df)
        
        df = df.sort(["Gender", "Season", "DayNum"])

        elos_list: list[dict] = []

        for (gender, season), season_df in df.group_by(["Gender", "Season"]):

            season_df = season_df.sort("DayNum")

            teams = set(season_df["lower_team_TeamID"]) | set(season_df["upper_team_TeamID"])
            elo_dict = {team: BASE_ELO for team in teams}

            for row in season_df.iter_rows(named=True):

                if row["target"] == 1:
                    w_team = row["lower_team_TeamID"]
                    l_team = row["upper_team_TeamID"]
                else:
                    w_team = row["upper_team_TeamID"]
                    l_team = row["lower_team_TeamID"]

                w_elo = elo_dict[w_team]
                l_elo = elo_dict[l_team]

                #add elos info of previous game
                elos_list.append({
                    "Gender": gender,
                    "Season": season,
                    "DayNum": row["DayNum"],
                    "TeamID": w_team,
                    "TeamElo": w_elo
                })
                elos_list.append({
                    "Gender": gender,
                    "Season": season,
                    "DayNum": row["DayNum"],
                    "TeamID": l_team,
                    "TeamElo": l_elo                    
                })
                #update elo
                w_new, l_new = update_elo(w_elo, l_elo)

                elo_dict[w_team] = w_new
                elo_dict[l_team] = l_new
                
        #create dataframe
        elos_df = pl.DataFrame(elos_list)
        
        #need to reset tournament to have zero data leakage
        elos_df = (
            elos_df
            .with_columns(
                #first day of tournament has all regular information
                pl.when(pl.col('DayNum') <= NCAA_MIN_DAY_NUM)
                .then(pl.col('TeamElo'))
                .when(pl.col('DayNum') > NCAA_MIN_DAY_NUM)
                .then(None)
                .otherwise(-10000)
                .alias('TeamElo')
            )
            .sort(['Season', 'Gender', 'DayNum', 'TeamID'])
            .with_columns(
                pl.col('TeamElo')
                .forward_fill()
                .over(['Season', 'Gender', 'TeamID'])
            )
        )
        #check if any error
        if elos_df.filter(pl.col('TeamElo')<0).height > 0:
            raise ValueError("Negative Elo scores found after forward fill!")

        #drop duplicated rows (2026, 131, 1361) has two match on same day...
        starting_rows_elos = get_number_of_rows(elos_df)
        elos_df = (
            elos_df
            # number of null per rows
            .with_columns(
                pl.sum_horizontal(pl.all().is_null()).alias('num_nulls')
            )
            .sort(['Season', 'Gender', 'DayNum', 'TeamID', 'num_nulls'])
            .unique(['Season', 'DayNum', 'Gender', 'TeamID'], keep='first')
            .drop('num_nulls')
        )
        ending_rows_elos = get_number_of_rows(elos_df)
        
        if starting_rows_elos != ending_rows_elos:
            logger.info(f"Dropped {starting_rows_elos - ending_rows_elos} duplicated rows in elos_df which has probably two matches")

        
        df = df.join(
            elos_df.rename({
                'TeamID': 'lower_team_TeamID',
                'TeamElo': 'lower_team_elo'
            }),
            on=['Season', 'Gender', 'DayNum', 'lower_team_TeamID'],
            how='left'
        )
        if get_number_of_rows(df) != starting_rows:
            # get duplicated rows
            duplicated_rows = df.filter(pl.struct(['Season', 'DayNum', 'Gender', 'ID']).is_duplicated())
            
            logger.info(duplicated_rows.select(['Season', 'DayNum', 'Gender', 'ID']))
            logger.error(f"Number of rows changed after joining lower team stats: {starting_rows} -> {get_number_of_rows(df)}")
            raise ValueError("Number of rows changed after joining lower team stats!")
        
        # Join for upper team
        logger.info('Joining running stats back to matchup data for upper team')
        df = df.join(
            elos_df.rename({
                'TeamID': 'upper_team_TeamID',
                'TeamElo': 'upper_team_elo'
            }),
            on=['Season', 'Gender', 'DayNum', 'upper_team_TeamID'],
            how='left'
        )
        if get_number_of_rows(df) != starting_rows:
            # get duplicated rows
            duplicated_rows = df.filter(pl.struct(['Season', 'DayNum', 'Gender', 'ID']).is_duplicated())
            
            logger.info(duplicated_rows.select(['Season', 'DayNum', 'Gender', 'ID']))
            logger.error(f"Number of rows changed after joining upper team stats: {starting_rows} -> {get_number_of_rows(df)}")
            raise ValueError("Number of rows changed after joining upper team stats!")

        ending_columns = df.schema.names()

        logger.info(f"Added {len(set(ending_columns) - set(starting_columns))} team season elo stats")
        return df
    
    def _team_season_diff_stats(self, df: pl.DataFrame, inference: bool) -> pl.DataFrame:
        logger.info('Calculating diff stats')
        starting_columns = df.schema.names()
        df = (
            df
            .with_columns(
                *[
                    (
                        pl.col(f'lower_{col}_rolmean_season') - 
                        pl.col(f'upper_{col}_rolmean_season')
                    ).alias(f'{col}_rolmean_season_diff')
                    for col in ROL_STAT_TO_DIFF
                ],
                (pl.col('lower_team_Seed') - pl.col('upper_team_Seed')).alias('Seed_diff'),
                (pl.col('lower_team_elo') - pl.col('upper_team_elo')).alias('Elo_diff')
            )
        )
        ending_columns = df.schema.names()

        logger.info(f"Added {len(set(ending_columns) - set(starting_columns))} team season running stats")
        return df
    
    def _team_season_running_stats(self, df: pl.DataFrame, inference: bool) -> pl.DataFrame:
        # Step 1: Unpivot/Melt - Create team-level rows
        # Create lower team rows
        logger.info('Calculating running stats')
        starting_columns = df.schema.names()

        df_lower = df.select([
            'Season', 'DayNum', 'Gender',
            'lower_team_TeamID',
            *[f'lower_{stat}' for stat in STAT_COLUMNS]
        ]).rename({
            'lower_team_TeamID': 'TeamID',
            **{f'lower_{stat}': stat for stat in STAT_COLUMNS}
        })
        
        # Create upper team rows
        df_upper = df.select([
            'Season', 'DayNum', 'Gender',
            'upper_team_TeamID',
            *[f'upper_{stat}' for stat in STAT_COLUMNS]
        ]).rename({
            'upper_team_TeamID': 'TeamID',
            **{f'upper_{stat}': stat for stat in STAT_COLUMNS}
        })
        
        # Combine into team-level dataset
        df_team = (
            pl.concat([df_lower, df_upper])
            .sort(['Season', 'Gender', 'TeamID', 'DayNum'])
        )
        #drop duplicated rows (2026, 131, 1361) has two match on same day...
        starting_rows_teams = get_number_of_rows(df_team)
        df_team = (
            df_team
            # number of null per rows
            .with_columns(
                pl.sum_horizontal(pl.all().is_null()).alias('num_nulls')
            )
            .sort(['Season', 'Gender', 'TeamID', 'DayNum', 'num_nulls'])
            .unique(['Season', 'DayNum', 'Gender', 'TeamID'], keep='first')
            .drop('num_nulls')
        )
        ending_rows_teams = get_number_of_rows(df_team)
        
        if starting_rows_teams != ending_rows_teams:
            logger.info(f"Dropped {starting_rows_teams - ending_rows_teams} duplicated rows in df_team which has probably two matches")
                  
        # Step 2: Calculate cumulative averages for each team
        logger.info('Calculating cumulative averages for each team')
        df_team = (
            df_team
            .with_columns(
                # Calculate cumulative average for FGA (and other stats as needed)
                *[
                    pl.when(pl.col('DayNum') < NCAA_MIN_DAY_NUM)
                    .then(
                        pl.col(stat)
                        .cast(pl.Float64)
                        .cum_sum()
                        .over(['Season', 'TeamID', 'Gender'])
                        / 
                        pl.col(stat)
                        .cast(pl.Float64)
                        .cum_count()
                        .over(['Season', 'TeamID', 'Gender'])
                    )
                    .otherwise(None)
                    .shift(1)
                    # exclude current day's stats to prevent data leakage
                    .over(['Season', 'TeamID', 'Gender'])
                    .alias(f'{stat}_rolmean_season')
                    for stat in STAT_COLUMNS
                ]
            )
        )

        # Forward fill to freeze at tournament start
        logger.info('Forward filling cumulative averages to freeze at tournament start')
        df_team = (
            df_team.with_columns(*[
                pl.col(f'{stat}_rolmean_season')
                .forward_fill()
                .over(['Season', 'TeamID', 'Gender'])
                for stat in STAT_COLUMNS
            ])
            .drop(*[stat for stat in STAT_COLUMNS])
        )

        # Step 3: Join back to original matchup data
        # Join for lower team
        starting_rows = get_number_of_rows(df)
        
        logger.info('Joining running stats back to matchup data for lower team')

        df = df.join(
            df_team.rename({
                'TeamID': 'lower_team_TeamID',
                **{f'{stat}_rolmean_season': f'lower_{stat}_rolmean_season' for stat in STAT_COLUMNS}
            }),
            on=['Season', 'DayNum', 'Gender', 'lower_team_TeamID'],
            how='left'
        )
        if get_number_of_rows(df) != starting_rows:
            # get duplicated rows
            duplicated_rows = df.filter(pl.struct(['Season', 'DayNum', 'Gender', 'ID']).is_duplicated())
            
            logger.info(duplicated_rows)
            logger.error(f"Number of rows changed after joining lower team stats: {starting_rows} -> {get_number_of_rows(df)}")
            raise ValueError("Number of rows changed after joining lower team stats!")
        
        # Join for upper team
        logger.info('Joining running stats back to matchup data for upper team')
        df = df.join(
            df_team.rename({
                'TeamID': 'upper_team_TeamID',
                **{f'{stat}_rolmean_season': f'upper_{stat}_rolmean_season' for stat in STAT_COLUMNS}
            }),
            on=['Season', 'DayNum', 'Gender', 'upper_team_TeamID'],
            how='left'
        )
        if get_number_of_rows(df) != starting_rows:
            # get duplicated rows
            duplicated_rows = df.filter(pl.struct(['Season', 'DayNum', 'Gender', 'ID']).is_duplicated())
            logger.info(duplicated_rows.select(['Season', 'DayNum', 'Gender', 'ID']))
            logger.error(f"Number of rows changed after joining upper team stats: {starting_rows} -> {get_number_of_rows(df)}")
            raise ValueError("Number of rows changed after joining upper team stats!")
        
        ending_columns = df.schema.names()

        logger.info(f"Added {len(set(ending_columns) - set(starting_columns))} team season running stats")
        return df
    
    def data_augmentation(self, df: pl.DataFrame) -> pl.DataFrame:
        # flip lower_team and upper_team to create
        train_dataset = df.filter(pl.col('train_stage') == 'train')
        
        logger.info(f'Adding {train_dataset.height} flipped samples for data augmentation')
        flipped_dataset = (
            train_dataset
            .with_columns(
                pl.col('lower_team_TeamID').alias('upper_team_TeamID'),
                pl.col('upper_team_TeamID').alias('lower_team_TeamID'),
                *[
                    pl.col(stat).alias(stat.replace('lower_', 'upper_'))
                    for stat in FEATURE_LIST if 'lower_' in stat
                ],
                *[
                    pl.col(stat).alias(stat.replace('upper_', 'lower_'))
                    for stat in FEATURE_LIST if 'upper_' in stat
                ],
                (1 - pl.col('target')).alias('target'),
                (pl.col('upper_team_Seed') - pl.col('lower_team_Seed')).alias('Seed_diff')
            )
        )
        #missing columns
        logger.info(set(flipped_dataset.schema.names())-set(df.schema.names()))
        df = pl.concat([df, flipped_dataset])
        return df

    def engineer_features(self, df: pl.DataFrame, inference: bool) -> pl.DataFrame:
        logger.info("Applying default feature engineering")
        # calculate information by team first
        df = (
            df
            .with_columns(
                *[
                    pl.col(f'lower_{stat}').cast(pl.Int64).alias(f'lower_{stat}')
                    for stat in BASE_STAT_COLUMNS
                ],
                *[
                    pl.col(f'upper_{stat}').cast(pl.Int64).alias(f'upper_{stat}')
                    for stat in BASE_STAT_COLUMNS
                ],
                pl.col('target').cast(pl.Int64).alias('target_for_feature')
            )
            .with_columns(
                [
                    (
                        (
                            pl.col('lower_Score') - 
                            pl.col('upper_Score')
                        )
                        .alias('lower_gapscore')
                    ),
                    (
                        (pl.col('upper_Score') - pl.col('lower_Score'))
                        .alias('upper_gapscore')
                    ),
                    pl.col('target_for_feature').alias('lower_win'),
                    pl.col('target_for_feature').alias('upper_loose'),
                    (1-pl.col('target_for_feature')).alias('upper_win'),
                    (1-pl.col('target_for_feature')).alias('lower_loose'),
                ]
            )
            .drop('target_for_feature')
        )
        
        df = self._team_season_running_stats(df, inference)
        df = self._team_season_elo(df, inference)
        df = self._team_season_diff_stats(df, inference)
        
        df = df.drop(
            *[f'lower_{stat}' for stat in STAT_COLUMNS],
            *[f'upper_{stat}' for stat in STAT_COLUMNS]
        )

        return df
    
    def select_features(self, df: pl.DataFrame, inference: bool) -> pl.DataFrame:
        logger.info("Applying default feature selection (all features)")
        dropped_columns = set(df.schema.names()) - set(FEATURE_LIST) - set(INDEX_COL_LIST) - {'target', 'train_stage', 'fold_info'}
        logger.info(f"Dropping {len(dropped_columns)} columns: {dropped_columns}")
        
        if inference:
            return df.select(FEATURE_LIST + INDEX_COL_LIST + ['train_stage'])
        
        else:
            return df.select(FEATURE_LIST + INDEX_COL_LIST + ['target', 'train_stage', 'fold_info'])
    
    def process(self, df: pl.DataFrame, inference: bool) -> tuple[pl.DataFrame, FeatureDict]:
        logger.info("Processing data with default transformation")

        df = self.engineer_features(df, inference)
        df = self.select_features(df, inference)
        
        if not inference:
            df = self.data_augmentation(df)
        
        feature_dict: FeatureDict = {
            'feature_list': FEATURE_LIST, 'categorical_list': CATEGORICAL_LIST, 
            'numerical_list': [col for col in FEATURE_LIST if col not in CATEGORICAL_LIST], 
            'target_list': ['target'], 'index_col_list': INDEX_COL_LIST, 'fold_col': 'fold_info'
        }
        return df, feature_dict