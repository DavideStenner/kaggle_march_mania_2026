import logging

import polars as pl

from ..utils.utils import get_number_of_rows, get_number_of_columns

logger = logging.getLogger(__name__)

def merge_dataset(_dataset_collection: dict[str, pl.DataFrame]) -> pl.DataFrame:
    
    dataset = pl.concat(
        [
            _dataset_collection['RegularSeasonDetailedResults'],
            _dataset_collection['NCAATourneyDetailedResults'],
        ]
    )
    starting_rows = get_number_of_rows(dataset)
    logger.info(f"Concatenated dataset has {starting_rows} rows and {get_number_of_columns(dataset)} columns.")
    
    dataset = dataset.join(
        _dataset_collection['Seasons'], 
        on=['Season', 'Gender'], how='left'
    )
    
    #add coach change information
    columns_coach = [
        'TeamID', 'NumRegularSeasonCoaches', 
        'RegularCoachChangeDayNum', 'NumCoachesPerSeason_PrevSeason', 'ConsecutiveSeasons_PrevSeason'
    ]
    
    dataset = dataset.join(
        _dataset_collection['TeamCoaches'].rename({coach_name: f"W{coach_name}" for coach_name in columns_coach}), 
        on=['Season', 'WTeamID', 'Gender'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['TeamCoaches'].rename({coach_name: f"L{coach_name}" for coach_name in columns_coach}), 
        on=['Season', 'LTeamID', 'Gender'], how='left'
    )
    null_dayzero_count = dataset.select(pl.col('DayZero').is_null().sum()).item()
    
    if null_dayzero_count > 0:
        logger.warning(f"There are {null_dayzero_count} null values in 'DayZero' column after merging with 'Seasons' dataset.")
        
    # add GameDate column by adding DayZero and DayNum, then drop DayZero which is useless after this transformation
    dataset = (
        dataset
        .with_columns(
            (pl.col('DayZero') + pl.duration(days=pl.col('DayNum')))
            .cast(pl.Date)
            .alias('GameDate')
        )
        .with_columns(
            pl.col('GameDate').dt.weekday().alias('GameWeekday'),
            pl.col('GameDate').dt.month().alias('GameMonth'),
        )
        .drop('DayZero')
    )
    
    # merge with teams dataset to get team names
    columns_teams = ['TeamID', 'TeamName', 'FirstD1Season', 'LastD1Season']
    
    dataset = dataset.join(
        _dataset_collection['Teams'].rename({teams_name: f"W{teams_name}" for teams_name in columns_teams}), 
        on=['WTeamID', 'Gender'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['Teams'].rename({teams_name: f"L{teams_name}" for teams_name in columns_teams}), 
        on=['LTeamID', 'Gender'], how='left'
    )
    # add game city information
    dataset = (
        dataset
        .join(
            _dataset_collection['GameCities'], 
            on=['Season', 'DayNum', 'WTeamID', 'LTeamID', 'SeasonType', 'Gender'], how='left'
        )
    )
    null_cityid_count = dataset.select(pl.col('CityID').is_null().sum()).item()
    
    if null_cityid_count > 0:
        logger.warning(f"There are {null_cityid_count} null values in 'CityID' column after merging with 'GameCities' dataset.")
        
    #add city information
    dataset = dataset.join(
        _dataset_collection['Cities'], 
        on='CityID', how='left'
    ).drop('CityID')
    
    # add conference information for winning team
    columns_teams = ['TeamID', 'ConfAbbrev']

    dataset = dataset.join(
        _dataset_collection['TeamConferences'].rename({teams_name: f"W{teams_name}" for teams_name in columns_teams}), 
        on=['Season', 'WTeamID', 'Gender'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['TeamConferences'].rename({teams_name: f"L{teams_name}" for teams_name in columns_teams}), 
        on=['Season', 'LTeamID', 'Gender'], how='left'
    )

    # add ID
    dataset = dataset.with_columns(
        pl.concat_str(
            [
                pl.col('Season').cast(pl.Utf8),
                pl.col('WTeamID').cast(pl.Utf8),
                pl.col('LTeamID').cast(pl.Utf8),
            ], 
            separator="_"
        ).alias('ID').cast(pl.Utf8)
    )
    ending_rows = get_number_of_rows(dataset)
    logger.info(
        "After adding ID, the dataset has {} fewer rows and {} columns.".format(
            starting_rows - ending_rows,
            get_number_of_columns(dataset)
        )
    )
    logger.info(
        f"{dataset.estimated_size()/(1024*1024):.2f} MB memory usage after merging datasets."
    )
    return dataset