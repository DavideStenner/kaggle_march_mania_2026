import logging

import polars as pl

from ...etl.utils.utils import get_number_of_rows

logger = logging.getLogger(__name__)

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
        pl.col('Seed').cast(pl.Utf8),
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
    ]
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('DayNum').cast(pl.UInt8),
        pl.col('WTeamID').cast(pl.UInt16),
        pl.col('WScore').cast(pl.UInt16),
        pl.col('LTeamID').cast(pl.UInt16),
        pl.col('LScore').cast(pl.UInt16),
        pl.col('WLoc').cast(pl.Utf8),
        pl.col('NumOT').cast(pl.UInt8),
        pl.lit('Regular').alias('SeasonType').cast(pl.Utf8),
        pl.lit(gender).alias('Gender').cast(pl.Utf8),
        *[pl.col("W" + col_name).cast(pl.Int16) for col_name in additional_count_columns],
        *[pl.col("L" + col_name).cast(pl.Int16) for col_name in additional_count_columns]
    )
    return data

# NCAATourneyDetailedResults
def get_ncaatourneydetailedresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    additional_count_columns = [
        "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"
    ]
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
        pl.lit(gender).alias('Gender').cast(pl.Utf8),
        *[pl.col("W" + col_name).cast(pl.Int16) for col_name in additional_count_columns],
        *[pl.col("L" + col_name).cast(pl.Int16) for col_name in additional_count_columns]
    )
    return data
# NCAATourneyCompactResults
def get_ncaatourneycompactresults(data: pl.DataFrame, gender: str) -> pl.DataFrame:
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


def get_conferences(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    return data

def get_conferencetourneygames(data: pl.DataFrame, gender: str) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('ConfAbbrev').cast(pl.Utf8),
        pl.col('DayNum').cast(pl.UInt8),
        pl.col('WTeamID').cast(pl.UInt16),
        pl.col('LTeamID').cast(pl.UInt16),
        pl.lit(gender).alias('Gender').cast(pl.Utf8)
    )
    return data

