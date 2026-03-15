import logging

import polars as pl

from ...etl.utils.utils import get_number_of_rows

logger = logging.getLogger(__name__)

RAGULAR_MIN_DAY_NUM, RAGULAR_MAX_DAY_NUM = 0, 132
NCAA_MIN_DAY_NUM, NCAA_MAX_DAY_NUM = 134, 154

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
    ] + [
        'Points', 'Rebounds', 'FGM2', 'FGA2'
    ]
    additional_float_columns = ['FGPerc', 'FG3Perc', 'FTPerc', 'FGM2Perc']
    data = (
        data
        #not available for inference
        .drop(['WLoc'])
        .with_columns(
            *[
                ((pl.col(T + 'FGM') - pl.col(T + 'FGM3')) * 2 + 3 * pl.col(T + 'FGM3') + pl.col(T + 'FTM')).alias(T + 'Points').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'OR') + pl.col(T + 'DR')).alias(T + 'Rebounds').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGM') - pl.col(T + 'FGM3')).alias(T + 'FGM2').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGA') - pl.col(T + 'FGA3')).alias(T + 'FGA2').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGM')/pl.col(T + 'FGA')).alias(T + 'FGPerc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGM3')/pl.col(T + 'FGA3')).alias(T + 'FG3Perc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FTM')/pl.col(T + 'FTA')).alias(T + 'FTPerc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            *[
                ((pl.col(T + 'FGM') - pl.col(T + 'FGM3'))/(pl.col(T + 'FGA') - pl.col(T + 'FGA3'))).alias(T + 'FGM2Perc').cast(pl.Float32)
                for T in ['W', 'L']
            ]
        )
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
            pl.col('NumOT').cast(pl.UInt8),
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
                for col_name in additional_count_columns + additional_float_columns + ['Score']
            ] +
            [
                pl.when(pl.col('WTeamID') == pl.col('upper_team_TeamID'))
                .then(pl.col("W" + col_name))
                .otherwise(pl.col("L" + col_name))
                .alias('upper_' + col_name)
                for col_name in additional_count_columns + additional_float_columns + ['Score']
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
            ['WTeamID', 'LTeamID', 'WScore', 'LScore'] +
            ["W" + col_name for col_name in additional_count_columns + additional_float_columns] +
            ["L" + col_name for col_name in additional_count_columns + additional_float_columns]
        )
    )
    return data

# NCAATourneyDetailedResults
def get_ncaatourneydetailedresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    additional_count_columns = [
        "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"
    ] + [
        'Points', 'Rebounds', 'FGM2', 'FGA2'
    ]
    additional_float_columns = ['FGPerc', 'FG3Perc', 'FTPerc', 'FGM2Perc']
    data = (
        data
        .drop(['WLoc'])
        .with_columns(
            *[
                ((pl.col(T + 'FGM') - pl.col(T + 'FGM3')) * 2 + 3 * pl.col(T + 'FGM3') + pl.col(T + 'FTM')).alias(T + 'Points').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'OR') + pl.col(T + 'DR')).alias(T + 'Rebounds').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGM') - pl.col(T + 'FGM3')).alias(T + 'FGM2').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGA') - pl.col(T + 'FGA3')).alias(T + 'FGA2').cast(pl.Int16)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGM')/pl.col(T + 'FGA')).alias(T + 'FGPerc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FGM3')/pl.col(T + 'FGA3')).alias(T + 'FG3Perc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            *[
                (pl.col(T + 'FTM')/pl.col(T + 'FTA')).alias(T + 'FTPerc').cast(pl.Float32)
                for T in ['W', 'L']
            ],
            *[
                ((pl.col(T + 'FGM') - pl.col(T + 'FGM3'))/(pl.col(T + 'FGA') - pl.col(T + 'FGA3'))).alias(T + 'FGM2Perc').cast(pl.Float32)
                for T in ['W', 'L']
            ]
        )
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
            pl.col('NumOT').cast(pl.UInt8),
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
                for col_name in additional_count_columns + additional_float_columns + ['Score']
            ] +
            [
                pl.when(pl.col('WTeamID') == pl.col('upper_team_TeamID'))
                .then(pl.col("W" + col_name))
                .otherwise(pl.col("L" + col_name))
                .alias('upper_' + col_name)
                for col_name in additional_count_columns + additional_float_columns + ['Score']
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
            ['WTeamID', 'LTeamID', 'WScore', 'LScore'] +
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

