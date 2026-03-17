import logging
import os

import numpy as np
import polars as pl

from numpy.typing import NDArray
from typing import Iterator, Tuple

logger = logging.getLogger(__name__)

def kfold_with_embargo(
    data: pl.DataFrame, time_col: str, num_fold: int, 
    embargo: int, min_time_to_use: int,
    split_with_percent: bool
) -> Iterator[Tuple[NDArray[np.int_], NDArray[np.int_]]]:
    #https://github.com/numerai/example-scripts/blob/495d3c13153c2068a87cf8c33196a787b2a0871f/utils.py#L79
    
    
    #get all the eras in the training data
    all_train_eras: NDArray[np.int_] = data[time_col].unique().to_numpy()

    if not np.issubdtype(all_train_eras.dtype, np.integer):
        raise ValueError("All values in time_col must be integers for kfold_with_embargo")
    
    if split_with_percent:
        max_eras: int = int(all_train_eras.max())

        if min_time_to_use > 0:
            logger.warning('Min time to use not implemented for percent split')
        
        if not any(data.flags[time_col].values()):
            raise ValueError('Time column has not been sorted.')

        cum_size_time: NDArray[np.floating] = (
            data
            .group_by(time_col)
            .agg(pl.len().alias('count'))
            .select(pl.col('count').cum_sum() / pl.col('count').sum())['count']
            .to_numpy()
            .reshape((-1))
        )

        # find the time values that correspond to the percent splits
        time_split = [np.where(cum_size_time >= i/num_fold)[0][0] for i in range(num_fold)]

        test_splits = [
            all_train_eras[
                (all_train_eras >= time_split[i]) &
                (all_train_eras < (time_split[i+1] if i < (num_fold - 1) else max_eras))
            ] for i in range(num_fold)
        ]
    
    else:
        number_eras = len(all_train_eras)
       
        #each test split has this length
        len_split = (
            number_eras - min_time_to_use
        ) // num_fold

        #create kfold split by selecting also a min time to use --> first min_time_to_use won't be use for test split
        #fix the last test split to have all the last eras, in case the number of eras wasn't divisible by cv
        test_splits = [
            all_train_eras[
                (min_time_to_use + (i * len_split)):
                (
                    (min_time_to_use + (i + 1) * len_split) 
                    if i < (num_fold - 1) 
                    else number_eras
                )
            ] for i in range(num_fold)
        ]

    # create train splits with embargo
    train_splits: list[NDArray[np.int_]] = []
    
    for test_split in test_splits:

        #get boundaries
        test_split_min, test_split_max = int(np.min(test_split)), int(np.max(test_split))

        # get all of the eras that aren't in the test split
        train_split_not_embargoed = [e for e in all_train_eras if not (test_split_min <= int(e) <= test_split_max)]
        
        # embargo the train split so we have no leakage.
        train_split = np.array([
            e for e in train_split_not_embargoed if
            abs(int(e) - test_split_max) > embargo and abs(int(e) - test_split_min) > embargo
        ])
        train_splits.append(train_split)

    # convenient way to iterate over train and test splits
    train_test_zip = zip(train_splits, test_splits)
    return train_test_zip

class FoldCreator:
    @staticmethod
    def create_fold(data: pl.DataFrame, time_col: str, embargo: int, num_fold: int) -> pl.DataFrame:

        #sort values and create integer index for fold split
        time_col_mapper = {time: idx for idx, time in enumerate(sorted(data[time_col].unique().to_list()))}

        if os.environ['PROJECT_STAGE'] == 'stage_1':
            logger.info("Creating folds with embargo for stage 1")
            data_time = data.filter(pl.col('train_stage') == 'train')
        
        elif os.environ['PROJECT_STAGE'] == 'stage_2':
            logger.info("Creating folds with embargo for stage 2")
            data_time = data.filter(pl.col('train_stage') == 'train')
        else:
            raise ValueError(
                f"Invalid PROJECT_STAGE: {os.environ['PROJECT_STAGE']}. Expected 'stage_1' or 'stage_2'."
            )
            
        data_time = (
            data_time
            .select(time_col)
            .with_columns(
                pl.col(time_col).replace(time_col_mapper).alias(time_col+"_idx")
            )
            .sort(time_col+"_idx")
        )
        fold_embargo_zip = kfold_with_embargo(
            data=data_time, time_col=time_col+"_idx", 
            num_fold=num_fold, embargo=embargo, 
            min_time_to_use=0, split_with_percent=True
        )
        fold_split = [
            [train_index, test_index]
            for train_index, test_index in fold_embargo_zip
        ]
        data_time = (
            data_time
            # get unique time values with their index
            .unique()
            .with_columns(
                (
                    (
                        pl.when(
                            pl.col(time_col+"_idx")
                            .is_in(fold_split[fold_][0])
                        )
                        .then(pl.lit('t'))
                        .when(
                            pl.col(time_col+"_idx")
                            .is_in(fold_split[fold_][1])
                        ).then(pl.lit('v')).otherwise(pl.lit('n'))
                        .alias(f'fold_{fold_}')
                    )
                    for fold_ in range(num_fold)
                )
            )
            .with_columns(
                pl.concat_str(
                    [f'fold_{x}' for x in range(num_fold)],
                    separator=', '
                ).alias('fold_info')
            )
            .drop([f'fold_{x}' for x in range(num_fold)])
            .drop(time_col+"_idx")
        )
        min_time = data_time[time_col].min()
        max_time = data_time[time_col].max()
        
        logger.info(
            f"Created {num_fold} folds with embargo of {embargo} on time column '{time_col}'. "
            f"Time range in data: [{min_time} → {max_time}]"
        )
        for fold_ in range(num_fold):
            fold_data = data_time.with_columns(
                (
                    pl.col('fold_info').str.split(', ')
                    .list.get(fold_)
                )
            )
            min_valid_time = fold_data.filter(pl.col('fold_info')=='v')[time_col].min()
            max_valid_time = fold_data.filter(pl.col('fold_info')=='v')[time_col].max()
            
            min_train_time = (
                fold_data
                .filter(pl.col('fold_info')=='t')
                # get the max time in the train split that is less than the min valid time, to check the embargo
                .filter(pl.col(time_col) < min_valid_time)
            )[time_col].max()
            
            max_train_time = (
                fold_data
                .filter(pl.col('fold_info')=='t')
                # get the min time in the train split that is greater than the max valid time, to check the embargo
                .filter(pl.col(time_col) > max_valid_time)
            )[time_col].min()
            
            logger.info(
                f"Fold {fold_} | Validation: [{min_valid_time} → {max_valid_time}] "
                f"| Embargo check → train_before={min_train_time}, train_after={max_train_time}"
            )
            
        data = data.join(data_time.select([time_col, 'fold_info']), on=time_col, how='left')
        
        if data.filter(pl.col('train_stage')=='train').filter(pl.col('fold_info').is_null()).height > 0:
            raise ValueError("Some rows in the data do not have fold information after the join. Please check the time column and fold creation logic.")
        
        return data