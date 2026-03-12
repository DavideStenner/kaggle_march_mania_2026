import logging

import polars as pl

from ..utils.utils import get_number_of_rows, get_number_of_columns

logger = logging.getLogger(__name__)

def show_column_added(dataset: pl.DataFrame, column_join: list[str]) -> None:
    logger.info(', '.join([col for col in dataset.columns if col not in column_join]))

def merge_dataset(_dataset_collection: dict[str, pl.DataFrame]) -> pl.DataFrame:
    
    dataset = pl.concat(
        [
            _dataset_collection['RegularSeasonDetailedResults'],
            _dataset_collection['NCAATourneyDetailedResults'],
        ]
    )
    starting_rows = get_number_of_rows(dataset)
    logger.info(f"Concatenated dataset has {starting_rows} rows and {get_number_of_columns(dataset)} columns.")
        
    #add coach change information
    columns_coach = [
        'TeamID', 'NumRegularSeasonCoaches', 
        'RegularCoachChangeDayNum', 'NumCoachesPerSeason_PrevSeason', 'ConsecutiveSeasons_PrevSeason'
    ]
    
    logger.info('Adding TeamCoaches dataset')
    dataset = dataset.join(
        _dataset_collection['TeamCoaches'].rename({coach_name: f"upper_team_{coach_name}" for coach_name in columns_coach}), 
        on=['Season', 'upper_team_TeamID', 'Gender'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['TeamCoaches'].rename({coach_name: f"lower_team_{coach_name}" for coach_name in columns_coach}), 
        on=['Season', 'lower_team_TeamID', 'Gender'], how='left'
    )
    show_column_added(_dataset_collection['TeamCoaches'], ['Season', 'TeamID', 'Gender'])
    
    # merge with teams dataset to get team names
    columns_teams = ['TeamID', 'TeamName', 'FirstD1Season', 'LastD1Season']
    logger.info('Adding Teams dataset')
    dataset = dataset.join(
        _dataset_collection['Teams'].rename({teams_name: f"upper_team_{teams_name}" for teams_name in columns_teams}), 
        on=['upper_team_TeamID', 'Gender'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['Teams'].rename({teams_name: f"lower_team_{teams_name}" for teams_name in columns_teams}), 
        on=['lower_team_TeamID', 'Gender'], how='left'
    )
    show_column_added(_dataset_collection['Teams'], ['TeamID', 'Gender'])
    
    # add conference information for winning team
    columns_teams = ['TeamID', 'ConfAbbrev']

    logger.info('Adding TeamConferences dataset')
    dataset = dataset.join(
        _dataset_collection['TeamConferences'].rename({teams_name: f"upper_team_{teams_name}" for teams_name in columns_teams}), 
        on=['Season', 'upper_team_TeamID', 'Gender'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['TeamConferences'].rename({teams_name: f"lower_team_{teams_name}" for teams_name in columns_teams}), 
        on=['Season', 'lower_team_TeamID', 'Gender'], how='left'
    )
    show_column_added(_dataset_collection['TeamConferences'], ['Season', 'TeamID', 'Gender'])
    
    # add Seed
    columns_seed = ['TeamID', 'Seed']
    logger.info('Adding Tourney Seed')
    dataset = dataset.join(
        _dataset_collection['NCAATourneySeeds'].rename({seed_col: f"upper_team_{seed_col}" for seed_col in columns_seed}), 
        on=['Season', 'upper_team_TeamID', 'Gender', 'SeasonType'], how='left'
    )
    dataset = dataset.join(
        _dataset_collection['NCAATourneySeeds'].rename({seed_col: f"lower_team_{seed_col}" for seed_col in columns_seed}), 
        on=['Season', 'lower_team_TeamID', 'Gender', 'SeasonType'], how='left'
    )
    show_column_added(_dataset_collection['NCAATourneySeeds'], ['Season', 'TeamID', 'Gender', 'SeasonType'])
    
    
    # add ID
    dataset = dataset.with_columns(
        pl.concat_str(
            [
                pl.col('Season').cast(pl.Utf8),
                pl.col('lower_team_TeamID').cast(pl.Utf8),
                pl.col('upper_team_TeamID').cast(pl.Utf8),
            ], 
            separator="_"
        ).alias('ID').cast(pl.Utf8)
    )
    #map Gender
    dataset = dataset.with_columns(
        pl.col('Gender').replace({'M': 0, 'W': 1}).cast(pl.UInt8).alias('Gender')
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

def merge_submission_dataset(_dataset_collection: dict[str, pl.DataFrame], submission: pl.DataFrame) -> pl.DataFrame:
    starting_rows = get_number_of_rows(submission)
    logger.info(f"Submission dataset has {starting_rows} rows and {get_number_of_columns(submission)} columns.")
    
    # add Gender from teams
    submission = submission.join(
        _dataset_collection['Teams'].select(['TeamID', 'Gender']).rename({'TeamID': 'upper_team_TeamID'}),
        on='upper_team_TeamID', how='left'
    )
    
    #add coach change information
    columns_coach = [
        'TeamID', 'NumRegularSeasonCoaches', 
        'RegularCoachChangeDayNum', 'NumCoachesPerSeason_PrevSeason', 'ConsecutiveSeasons_PrevSeason'
    ]
    
    # merge with teams dataset to get team names
    columns_teams = ['TeamID', 'TeamName', 'FirstD1Season', 'LastD1Season']
    logger.info('Adding Teams dataset')
    submission = submission.join(
        _dataset_collection['Teams'].rename({teams_name: f"upper_team_{teams_name}" for teams_name in columns_teams}), 
        on=['upper_team_TeamID', 'Gender'], how='left'
    )
    submission = submission.join(
        _dataset_collection['Teams'].rename({teams_name: f"lower_team_{teams_name}" for teams_name in columns_teams}), 
        on=['lower_team_TeamID', 'Gender'], how='left'
    )
    show_column_added(_dataset_collection['Teams'], ['TeamID', 'Gender'])
    
    if get_number_of_rows(submission) != starting_rows:
        logger.error(f"Number of rows changed after adding Teams dataset. Expected {starting_rows}, got {get_number_of_rows(submission)}.")
        raise ValueError("Number of rows changed after adding Teams dataset.")
    
    logger.info('Adding TeamCoaches dataset')
    submission = submission.join(
        _dataset_collection['TeamCoaches'].rename({coach_name: f"upper_team_{coach_name}" for coach_name in columns_coach}), 
        on=['Season', 'upper_team_TeamID', 'Gender'], how='left'
    )
    submission = submission.join(
        _dataset_collection['TeamCoaches'].rename({coach_name: f"lower_team_{coach_name}" for coach_name in columns_coach}), 
        on=['Season', 'lower_team_TeamID', 'Gender'], how='left'
    )
    show_column_added(_dataset_collection['TeamCoaches'], ['Season', 'TeamID', 'Gender'])
        
    # add conference information for winning team
    columns_teams = ['TeamID', 'ConfAbbrev']

    logger.info('Adding TeamConferences dataset')
    submission = submission.join(
        _dataset_collection['TeamConferences'].rename({teams_name: f"upper_team_{teams_name}" for teams_name in columns_teams}), 
        on=['Season', 'upper_team_TeamID', 'Gender'], how='left'
    )
    submission = submission.join(
        _dataset_collection['TeamConferences'].rename({teams_name: f"lower_team_{teams_name}" for teams_name in columns_teams}), 
        on=['Season', 'lower_team_TeamID', 'Gender'], how='left'
    )
    show_column_added(_dataset_collection['TeamConferences'], ['Season', 'TeamID', 'Gender'])
    
    # add Seed
    columns_seed = ['TeamID', 'Seed']
    logger.info('Adding Tourney Seed')
    submission = submission.join(
        _dataset_collection['NCAATourneySeeds'].rename({seed_col: f"upper_team_{seed_col}" for seed_col in columns_seed}), 
        on=['Season', 'upper_team_TeamID', 'Gender', 'SeasonType'], how='left'
    )
    submission = submission.join(
        _dataset_collection['NCAATourneySeeds'].rename({seed_col: f"lower_team_{seed_col}" for seed_col in columns_seed}), 
        on=['Season', 'lower_team_TeamID', 'Gender', 'SeasonType'], how='left'
    )
    show_column_added(_dataset_collection['NCAATourneySeeds'], ['Season', 'TeamID', 'Gender', 'SeasonType'])
    
    #map Gender
    submission = submission.with_columns(
        pl.col('Gender').replace({'M': 0, 'W': 1}).cast(pl.UInt8).alias('Gender')
    )
    ending_rows = get_number_of_rows(submission)
    
    if ending_rows != starting_rows:
        logger.error(f"Number of rows changed after merging datasets. Expected {starting_rows}, got {ending_rows}.")
        raise ValueError("Number of rows changed after merging datasets.")
    
    logger.info(
        "After merging datasets to submission has {} columns.".format(
            get_number_of_columns(submission)
        )
    )
    logger.info(
        f"{submission.estimated_size()/(1024*1024):.2f} MB memory usage after merging datasets."
    )
    return submission