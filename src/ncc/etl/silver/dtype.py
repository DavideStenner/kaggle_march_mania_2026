import logging

import polars as pl
import polars.selectors as cs

logger = logging.getLogger(__name__)

def get_unsigned_integer_type(
    number_different_cat_values: int,
) -> pl.DataType:
    
    if number_different_cat_values < 255:
        return pl.UInt8()
    
    elif number_different_cat_values < 65535:
        return pl.UInt16()
    
    elif number_different_cat_values < 4294967295:
        return pl.UInt32()
    
    else:
        return pl.UInt64()
    
def get_mapper_categorical(
        data: pl.DataFrame, 
        exclude_columns: list[str] = [],
        check_cat_length: int = 200,
        message_error: str = 'Categories {col} has over {num_different_cat_values} different values.'
    ) -> dict[str, dict[str, int]]:
    """
    check dataset and return int remapped dataset.
    It save the remapper

    Args:
        data (pl.DataFrame): dataset
        exclude_columns (list[str], optional): list of columns to exclude from remapping. Defaults to [].
        check_cat_length (int): number of different categories which raise a warning
        message_error (str): message to log when a column has over check_cat_length different values

    Returns:
        dict[str, dict[str, int]]: mapping dictionary
    """
    mapper_mask_col: dict[str, dict[str, int]] = {}

    categorical_col = data.select(cs.by_dtype(pl.String)).columns
    
    for col in  categorical_col:
        
        if col in exclude_columns:
            continue
        
        unique_values: list[str] = (
            data[col]
            .drop_nulls().unique()
            .sort().to_list()
        )
        
        mapper_mask_col[col] = {
            value: i 
            for i, value in enumerate(unique_values)
        }
        num_different_cat_values = len(mapper_mask_col[col].values())
        
        if  (num_different_cat_values < 2) | (num_different_cat_values > check_cat_length):
            logger.info(
                message_error.format(
                    col=col, 
                    num_different_cat_values=num_different_cat_values
                )
            )
    
    return mapper_mask_col