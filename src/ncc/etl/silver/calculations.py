import logging

import polars as pl

from ...etl.utils.utils import get_number_of_rows

logger = logging.getLogger(__name__)

RAGULAR_MIN_DAY_NUM, RAGULAR_MAX_DAY_NUM = 0, 132
NCAA_MIN_DAY_NUM, NCAA_MAX_DAY_NUM = 134, 154

NEW_MATCH_INT_COLUMNS = ["Points", "Rebounds", "FGM2", "FGA2", "RebMargin"]
NEW_MATCH_FLOAT_COLUMNS = [
    "FGPerc", "FG3Perc", "FTPerc", "FGM2Perc", "eFG", 
    "ThreeRate", "FTRate", "TwoRate", "ORRate", "DRRate", 
    "ASTRate", "AST_TO", "TO_Rate", "TO_Margin", "Poss", "TS", "OffRtg", 
    "DefRtg", "NetRtg"
]
NEW_MATCH_STATS_COLUMNS = NEW_MATCH_INT_COLUMNS + NEW_MATCH_FLOAT_COLUMNS

SWAP_WL_DICT = {
    'W': 'L',
    'L': 'W'
}
def _get_match_stats(data: pl.DataFrame) -> pl.DataFrame:
    data = (
        data
        .with_columns(
            # Points = 2*(FGM - FGM3) + 3*FGM3 + FTM
            *[
                ((pl.col(T + 'FGM') - pl.col(T + 'FGM3')) * 2 + 3 * pl.col(T + 'FGM3') + pl.col(T + 'FTM')).alias(T + 'Points').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            # Rebounds = OR + DR
            *[
                (pl.col(T + 'OR') + pl.col(T + 'DR')).alias(T + 'Rebounds').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            # FGM2 = FGM - FGM3
            *[
                (pl.col(T + 'FGM') - pl.col(T + 'FGM3')).alias(T + 'FGM2').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            # FGA2 = FGA - FGA3
            *[
                (pl.col(T + 'FGA') - pl.col(T + 'FGA3')).alias(T + 'FGA2').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            # FGPerc = FGM / FGA
            *[
                pl.when(pl.col(T + 'FGA') != 0)
                .then(pl.col(T + 'FGM')/pl.col(T + 'FGA'))
                .otherwise(None)
                .alias(T + 'FGPerc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # FG3Perc = FGM3 / FGA3
            *[
                pl.when(pl.col(T + 'FGA3') != 0)
                .then(pl.col(T + 'FGM3')/pl.col(T + 'FGA3'))
                .otherwise(None)
                .alias(T + 'FG3Perc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # FTPerc = FTM / FTA
            *[
                pl.when(pl.col(T + 'FTA') != 0)
                .then(pl.col(T + 'FTM')/pl.col(T + 'FTA'))
                .otherwise(None)
                .alias(T + 'FTPerc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # FGM2% = (FGM - FGM3) / (FGA - FGA3)
            *[
                pl.when((pl.col(T + 'FGA') - pl.col(T + 'FGA3')) != 0)
                .then((pl.col(T + 'FGM') - pl.col(T + 'FGM3'))/(pl.col(T + 'FGA') - pl.col(T + 'FGA3')))
                .otherwise(None)
                .alias(T + 'FGM2Perc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # eFG = (FGM + 0.5*FGM3) / FGA
            *[
                pl.when(pl.col(T + 'FGA') != 0)
                .then((pl.col(T + 'FGM') + 0.5 * pl.col(T + 'FGM3')) / pl.col(T + 'FGA'))
                .otherwise(None)
                .alias(T + 'eFG').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # Three_rate = FGA3 / FGA
            *[
                pl.when(pl.col(T + 'FGA') != 0)
                .then(pl.col(T + 'FGA3') / pl.col(T + 'FGA'))
                .otherwise(None)
                .alias(T + 'ThreeRate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # FT_rate = FTA / FGA
            *[
                pl.when(pl.col(T + 'FGA') != 0)
                .then(pl.col(T + 'FTA') / pl.col(T + 'FGA'))
                .otherwise(None)
                .alias(T + 'FTRate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # Two_rate = (FGA - FGA3) / FGA
            *[
                pl.when(pl.col(T + 'FGA') != 0)
                .then((pl.col(T + 'FGA') - pl.col(T + 'FGA3')) / pl.col(T + 'FGA'))
                .otherwise(None)
                .alias(T + 'TwoRate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # OR_rate = OR / (OR + OppDR)
            *[
                pl.when((pl.col(T + 'OR') + pl.col(SWAP_WL_DICT[T] + 'DR')) != 0)
                .then(pl.col(T + 'OR') / (pl.col(T + 'OR') + pl.col(SWAP_WL_DICT[T] + 'DR')))
                .otherwise(None)
                .alias(T + 'ORRate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # DR_rate = DR / (DR + OppOR)
            *[
                pl.when((pl.col(T + 'DR') + pl.col(SWAP_WL_DICT[T] + 'OR')) != 0)
                .then(pl.col(T + 'DR') / (pl.col(T + 'DR') + pl.col(SWAP_WL_DICT[T] + 'OR')))
                .otherwise(None)
                .alias(T + 'DRRate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # Reb_margin = (OR + DR) - (OppOR + OppDR)
            *[
                ((pl.col(T + 'OR') + pl.col(T + 'DR')) - (pl.col(SWAP_WL_DICT[T] + 'OR') + pl.col(SWAP_WL_DICT[T] + 'DR'))).alias(T + 'RebMargin').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            # AST_rate = AST / FGM
            *[
                pl.when(pl.col(T + 'FGM') != 0)
                .then(pl.col(T + 'Ast') / pl.col(T + 'FGM'))
                .otherwise(None)
                .alias(T + 'ASTRate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # AST_TO = AST / TO
            *[
                pl.when(pl.col(T + 'TO') != 0)
                .then(pl.col(T + 'Ast') / pl.col(T + 'TO'))
                .otherwise(None)
                .alias(T + 'AST_TO').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # TO_rate = TO / Poss
            *[
                pl.when((2*(pl.col(T + 'FGA') + 0.44*pl.col(T + 'FTA'))) != 0)
                .then(pl.col(T + 'TO') / (2*(pl.col(T + 'FGA') + 0.44*pl.col(T + 'FTA'))))
                .otherwise(None)
                .alias(T + 'TO_Rate').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # TO_margin = OppTO - TO
            *[
                (pl.col(SWAP_WL_DICT[T] + 'TO') - pl.col(T + 'TO')).alias(T + 'TO_Margin').cast(pl.Float32)
                for T in ['W', 'L']
            ], 
            # Poss = FGA - OR + TO + 0.44*FTA
            *[
                (pl.col(T + 'FGA') - pl.col(T + 'OR') + pl.col(T + 'TO') + 0.44*pl.col(T + 'FTA')).alias(T + 'Poss').cast(pl.Float32)
                for T in ['W', 'L']
            ]
        )
        .with_columns(
            # TS = Points / (2*(FGA + 0.44*FTA))
            *[
                pl.when((2*(pl.col(T + 'FGA') + 0.44*pl.col(T + 'FTA'))) != 0)
                .then(pl.col(T + 'Points') / (2*(pl.col(T + 'FGA') + 0.44*pl.col(T + 'FTA'))))
                .otherwise(None)
                .alias(T + 'TS').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # OffRtg = 100 * Points / Poss
            *[
                pl.when(pl.col(T + 'Poss') != 0)
                .then(100 * pl.col(T + 'Points') / pl.col(T + 'Poss'))
                .otherwise(None)
                .alias(T + 'OffRtg').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            # DefRtg = 100 * OppPoints / OppPoss
            *[
                pl.when(pl.col(SWAP_WL_DICT[T] + 'Poss') != 0)
                .then(100 * pl.col(SWAP_WL_DICT[T] + 'Points') / pl.col(SWAP_WL_DICT[T] + 'Poss'))
                .otherwise(None)
                .alias(T + 'DefRtg').cast(pl.Float32)
                for T in ['W', 'L']
            ],
        )
        .with_columns(
            # NetRtg = OffRtg - DefRtg
            *[
                (pl.col(T + 'OffRtg') - pl.col(T + 'DefRtg')).alias(T + 'NetRtg').cast(pl.Float32)
                for T in ['W', 'L']
            ]
        )
    )
    return data

# SECTION 1 BASICS
# TEAMS
def get_teams(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    columns_expr_list = [
        pl.col('TeamID').cast(pl.UInt16),
        pl.col('TeamName').cast(pl.Utf8),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    ]
    if gender == "M":
        columns_expr_list.extend([
            pl.col('FirstD1Season').cast(pl.UInt16),
            pl.col('LastD1Season').cast(pl.UInt16)
        ])
    else:
        columns_expr_list.extend([
            pl.lit(None).alias('FirstD1Season').cast(pl.UInt16),
            pl.lit(None).alias('LastD1Season').cast(pl.UInt16)
        ])
        
    data = (
        data.with_columns(
            *columns_expr_list
        )
        .select(['TeamID', 'TeamName', 'FirstD1Season', 'LastD1Season', 'Gender'])
    )
    return data

#SEASONS
def get_seasons(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = (
        data
        .with_columns(
            pl.col('Season').cast(pl.UInt16),
            #combine with daynum to get date
            pl.col('DayZero').str.to_date("%m/%d/%Y").cast(pl.Date),
            pl.lit(gender).alias('Gender').cast(pl.Utf8)
        )
        .drop(['RegionW', 'RegionX', 'RegionY', 'RegionZ'])
    )
    return data

# NCAATourneySeeds
def get_ncaatourneyseeds(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('Seed').cast(pl.Utf8).str.slice(1, 2).cast(pl.Int16),
        pl.lit('NCAA').alias('SeasonType').cast(pl.Utf8),
        pl.col('TeamID').cast(pl.UInt16),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    )
    return data

# RegularSeasonCompactResults
def get_regularseasoncompactresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        
        # offset from MSeasons.DayZero
        pl.col('DayNum').cast(pl.UInt8),
        pl.col('WTeamID').cast(pl.UInt16),
        pl.col('WScore').cast(pl.UInt16),
        pl.col('LTeamID').cast(pl.UInt16),
        pl.col('LScore').cast(pl.UInt16),
        pl.col('WLoc').cast(pl.Utf8),
        pl.col('NumOT').cast(pl.UInt8),
        pl.lit('Regular').alias('SeasonType').cast(pl.Utf8),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    )
    return data

# RegularSeasonDetailedResults
def get_regularseasondetailedresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    additional_count_columns = [
        "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"
    ] + NEW_MATCH_INT_COLUMNS
    additional_float_columns = NEW_MATCH_FLOAT_COLUMNS
    
    data = (
        _get_match_stats(data)
        #not available for inference
        .drop(['WLoc'])
        .with_columns(
            pl.col('Season').cast(pl.UInt16),
            pl.col('DayNum').cast(pl.UInt8),
            (
                pl.when(pl.col('DayNum')<NCAA_MIN_DAY_NUM)
                .then(pl.col('DayNum'))
                .otherwise(pl.min('DayNum'))
                .alias('DayNumFeat').cast(pl.UInt8)
            ),
            pl.col('WTeamID').cast(pl.UInt16),
            pl.col('WScore').cast(pl.Int16),
            pl.col('LTeamID').cast(pl.UInt16),
            pl.col('LScore').cast(pl.Int16),
            pl.col('NumOT').alias('WNumOT').cast(pl.Int16),
            pl.col('NumOT').alias('LNumOT').cast(pl.Int16),
            pl.lit('Regular').alias('SeasonType').cast(pl.Utf8),
            pl.lit(gender).alias('Gender').cast(pl.Utf8),
            *[pl.col("W" + col_name).cast(pl.Int16) for col_name in additional_count_columns],
            *[pl.col("L" + col_name).cast(pl.Int16) for col_name in additional_count_columns]
        )
        #rename from winning losing to team1, team2 as 
        #competition logic require
        .with_columns(
            pl.min_horizontal('WTeamID', 'LTeamID').alias('lower_team_TeamID'),
            pl.max_horizontal('WTeamID', 'LTeamID').alias('upper_team_TeamID')
        )
        .with_columns(
            # check lower team information
            [
                pl.when(pl.col('WTeamID') == pl.col('lower_team_TeamID'))
                .then(pl.col("W" + col_name))
                .otherwise(pl.col("L" + col_name))
                .alias('lower_' + col_name)
                for col_name in additional_count_columns + additional_float_columns + ['Score', 'NumOT']
            ] +
            [
                pl.when(pl.col('WTeamID') == pl.col('upper_team_TeamID'))
                .then(pl.col("W" + col_name))
                .otherwise(pl.col("L" + col_name))
                .alias('upper_' + col_name)
                for col_name in additional_count_columns + additional_float_columns + ['Score', 'NumOT']
            ]
        )
        # add target
        .with_columns(
            (
                pl.col('WTeamID') == pl.col('lower_team_TeamID')
            )
            .cast(pl.UInt8)
            .alias('target')
        )
        .drop(
            ['WTeamID', 'LTeamID', 'WScore', 'LScore', 'WNumOT', 'LNumOT', 'NumOT'] +
            ["W" + col_name for col_name in additional_count_columns + additional_float_columns] +
            ["L" + col_name for col_name in additional_count_columns + additional_float_columns]
        )
    )
    return data

# NCAATourneyDetailedResults
def get_ncaatourneydetailedresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    additional_count_columns = [
        "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"
    ] + NEW_MATCH_INT_COLUMNS
    additional_float_columns = NEW_MATCH_FLOAT_COLUMNS

    data = (
        _get_match_stats(data)
        .drop(['WLoc'])
        .with_columns(
            pl.col('Season').cast(pl.UInt16),
            pl.col('DayNum').cast(pl.UInt8),
            (
                pl.when(pl.col('DayNum')<NCAA_MIN_DAY_NUM)
                .then(pl.col('DayNum'))
                .otherwise(pl.min('DayNum'))
                .alias('DayNumFeat').cast(pl.UInt8)
            ),
            pl.col('WTeamID').cast(pl.UInt16),
            pl.col('WScore').cast(pl.Int16),
            pl.col('LTeamID').cast(pl.UInt16),
            pl.col('LScore').cast(pl.Int16),
            pl.col('NumOT').alias('WNumOT').cast(pl.Int16),
            pl.col('NumOT').alias('LNumOT').cast(pl.Int16),
            pl.lit('NCAA').alias('SeasonType').cast(pl.Utf8),
            pl.lit(gender).alias('Gender').cast(pl.Utf8),
            *[pl.col("W" + col_name).cast(pl.Int16) for col_name in additional_count_columns],
            *[pl.col("L" + col_name).cast(pl.Int16) for col_name in additional_count_columns]
        )
        #rename from winning losing to team1, team2 as 
        #competition logic require
        .with_columns(
            pl.min_horizontal('WTeamID', 'LTeamID').alias('lower_team_TeamID'),
            pl.max_horizontal('WTeamID', 'LTeamID').alias('upper_team_TeamID')
        )
        #TO DO ADD AUGMENTATION BY SWAPPING TEAM ID
        .with_columns(
            # check lower team information
            [
                pl.when(pl.col('WTeamID') == pl.col('lower_team_TeamID'))
                .then(pl.col("W" + col_name))
                .otherwise(pl.col("L" + col_name))
                .alias('lower_' + col_name)
                for col_name in additional_count_columns + additional_float_columns + ['Score', 'NumOT']
            ] +
            [
                pl.when(pl.col('WTeamID') == pl.col('upper_team_TeamID'))
                .then(pl.col("W" + col_name))
                .otherwise(pl.col("L" + col_name))
                .alias('upper_' + col_name)
                for col_name in additional_count_columns + additional_float_columns + ['Score', 'NumOT']
            ]
        )
        # add target
        .with_columns(
            (
                pl.col('WTeamID') == pl.col('lower_team_TeamID')
            )
            .cast(pl.UInt8)
            .alias('target')
        )
        .drop(
            ['WTeamID', 'LTeamID', 'WScore', 'LScore', 'WNumOT', 'LNumOT', 'NumOT'] +
            ["W" + col_name for col_name in additional_count_columns + additional_float_columns] +
            ["L" + col_name for col_name in additional_count_columns + additional_float_columns]
        )
    )
    return data
# NCAATourneyCompactResults
def get_ncaatourneycompactresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    raise NotImplementedError("NCAATourneyCompactResults is not implemented yet as it is not used in the current feature set.")
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('DayNum').cast(pl.UInt8),
        pl.col('WTeamID').cast(pl.UInt16),
        pl.col('WScore').cast(pl.UInt16),
        pl.col('LTeamID').cast(pl.UInt16),
        pl.col('LScore').cast(pl.UInt16),
        pl.col('WLoc').cast(pl.Utf8),
        pl.col('NumOT').cast(pl.UInt8),
        pl.lit('NCAA').alias('SeasonType').cast(pl.Utf8),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    )
    return data

#END OF BASICS

#UTILS
def get_gamecities(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    starting_rows = get_number_of_rows(data)
    data = (
        data
        .filter(pl.col('CRType').is_in(['Regular', 'NCAA']))
        .with_columns(
            pl.col('Season').cast(pl.UInt16),
            pl.col('DayNum').cast(pl.UInt8),
            pl.col('WTeamID').cast(pl.UInt16),
            pl.col('LTeamID').cast(pl.UInt16),
            pl.col('CRType').cast(pl.Utf8),
            pl.col('CityID').cast(pl.UInt16),
            pl.lit(gender).alias('Gender').cast(pl.Utf8)
        )
        .with_columns(
            pl.min_horizontal('WTeamID', 'LTeamID').alias('lower_team_TeamID'),
            pl.max_horizontal('WTeamID', 'LTeamID').alias('upper_team_TeamID')
        )
        .drop(['WTeamID', 'LTeamID'])
        .rename({'CRType': 'SeasonType'})
    )
    logger.info(f"Filtered only Regular and NCAA games {starting_rows - get_number_of_rows(data)} rows removed.")
    return data

def get_cities(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('CityID').cast(pl.UInt16),
        pl.col('City').cast(pl.Utf8),
        pl.col('State').cast(pl.Utf8),
    )

    return data

def get_massey_ordinals(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('RankingDayNum').cast(pl.UInt8),
        pl.col('TeamID').cast(pl.UInt16),
        pl.col('OrdinalRank').cast(pl.UInt16),
        pl.col('SystemName').cast(pl.Utf8),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    )
    return data

#END OF UTILS


# START OF SUPPLEMENT
def get_mteamcoaches(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = (
        data
        .with_columns(
            pl.col('Season').cast(pl.UInt16),
            pl.col('TeamID').cast(pl.UInt16),
            pl.col('FirstDayNum').cast(pl.UInt8),
            pl.col('LastDayNum').cast(pl.UInt8),
            pl.col('CoachName').cast(pl.Utf8),
            ((pl.col('FirstDayNum') == RAGULAR_MIN_DAY_NUM) & (pl.col('LastDayNum') >= RAGULAR_MAX_DAY_NUM)).cast(pl.Boolean).alias('IsHeadCoach_regular'),
            #to lag to use as feature
            ((pl.col('FirstDayNum') == RAGULAR_MIN_DAY_NUM) & (pl.col('LastDayNum') == NCAA_MAX_DAY_NUM)).cast(pl.Boolean).alias('IsFullSeasonCoach'),
            pl.lit(gender).alias('Gender').cast(pl.Utf8)
        )
        .sort(['Season', 'TeamID', 'Gender', 'FirstDayNum'])
        #todo add consecutive season for same coach
        .with_columns(
            (
                #not full season coach
                (~pl.col('IsFullSeasonCoach')) |
                #now coach change from previous season
                (pl.col('CoachName') != pl.col('CoachName').shift(1)) |
                #previous season not full season coach
                (~pl.col('IsFullSeasonCoach').shift(1))
            )
            .cum_sum()
            .over(['TeamID'])
            .alias('__consecutivegroup__')
        )
        .with_columns(
            pl.when(pl.col('IsFullSeasonCoach'))
            .then(
                pl.col('Season').cum_count().over(['TeamID', '__consecutivegroup__'])
            )
            .otherwise(0)
            .alias('ConsecutiveSeasons')
        )
        .drop('__consecutivegroup__')
    )
    data = (
        data
        .group_by(['Season', 'TeamID', 'Gender'])
        .agg(
            #NCAA MUST BE SHIFTED
            (
                pl.col('CoachName')
                .n_unique()
                .cast(pl.UInt8)
                .alias('NumCoachesPerSeason')  
            ),
            pl.col('ConsecutiveSeasons').max(),
            #REGULAR NOT SHIFTED
            (
                pl.col('CoachName')
                .filter(pl.col('IsHeadCoach_regular'))
                .n_unique()
                .cast(pl.UInt8)
                .alias('NumRegularSeasonCoaches')
            ),
            (
                pl.col('LastDayNum')
                .filter(pl.col('LastDayNum') < RAGULAR_MAX_DAY_NUM)
                .min()
                .cast(pl.UInt8)
                .alias('RegularCoachChangeDayNum')
            )
        )
        .sort(['Season', 'TeamID', 'Gender'])
        # shift number of coaches for data leakage prevention, we want to know how many coaches a team had in the previous season, not the current one
        .with_columns(
            (
                pl.col('NumCoachesPerSeason')
                .shift(1)
                .over(['TeamID', 'Gender'])
                .alias('NumCoachesPerSeason_PrevSeason')
                .cast(pl.UInt8)
            ),
            (
                pl.col('ConsecutiveSeasons')
                .shift(1)
                .over(['TeamID', 'Gender'])
                .alias('ConsecutiveSeasons_PrevSeason')
                .cast(pl.UInt8)
            )
        )
        .sort(['Season', 'TeamID', 'Gender'])
        .select(
            [
                'Season', 'TeamID', 'Gender', 'NumRegularSeasonCoaches', 
                'RegularCoachChangeDayNum', 'NumCoachesPerSeason_PrevSeason', 'ConsecutiveSeasons_PrevSeason'
            ]
        )
    )
    number_num_coaches_per_season_null = data.select(pl.col('NumCoachesPerSeason_PrevSeason').is_null().sum()).item()
    logger.info(f"Number of null values in NumCoachesPerSeason_PrevSeason filled with standard 1: {number_num_coaches_per_season_null}")

    return data

def get_teamconferences(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('TeamID').cast(pl.UInt16),
        pl.col('ConfAbbrev').cast(pl.Utf8),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    )
    return data

def get_conferencetourneygames(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = (
        data.with_columns(
            pl.col('Season').cast(pl.UInt16),
            pl.col('ConfAbbrev').cast(pl.Utf8),
            pl.col('DayNum').cast(pl.UInt8),
            pl.col('WTeamID').cast(pl.UInt16),
            pl.col('LTeamID').cast(pl.UInt16),
            pl.lit(gender).alias('Gender').cast(pl.Utf8)
        )
        .with_columns(
            pl.min_horizontal('WTeamID', 'LTeamID').alias('lower_team_TeamID'),
            pl.max_horizontal('WTeamID', 'LTeamID').alias('upper_team_TeamID')
        )
        .drop(['WTeamID', 'LTeamID'])
    )
    return data

