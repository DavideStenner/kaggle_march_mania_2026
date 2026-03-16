import logging

import polars as pl

from typing import Any, Union

logger = logging.getLogger(__name__)

def collect_item(data: Union[pl.DataFrame, pl.LazyFrame]) -> Any:
    """Collect item from lazy or eager DataFrame"""
    if isinstance(data, pl.LazyFrame):
        return data.collect().item()
    return data.item()

def get_number_of_rows(data: pl.DataFrame) -> int:
    """Get row count from lazy or eager DataFrame"""
    return collect_item(data.select(pl.len()))

def get_columns_list(data: pl.DataFrame) -> list[str]:
    """Get column names from lazy or eager DataFrame"""
    return data.collect_schema().names()

def get_number_of_columns(data: pl.DataFrame) -> int:
    """Get column count from lazy or eager DataFrame"""
    return len(get_columns_list(data))

def get_data_stats(data: pl.DataFrame, column_list: list[str], data_name: str) -> None:
    """Get stats for specified columns in a DataFrame"""
    list_of_record = []
    
    for col in column_list:
        base_stat = {
            'column': col,
            'num_nulls': data.select(pl.col(col).is_null().sum()).item(),
            'num_unique': data.select(pl.col(col).n_unique()).item()
        }
        if data[col].dtype != pl.Utf8:
            base_stat.update({
                "min_value": data.select(pl.col(col).min()).item(),
                "max_value": data.select(pl.col(col).max()).item(),
                "mean_value": data.select(pl.col(col).mean()).item()
            })
        else:
            base_stat.update({
                "min_value": None,
                "max_value": None,
                "mean_value": None
            })
        list_of_record.append(base_stat)
        
    df_stats = pl.DataFrame(list_of_record)
    
    with pl.Config(
        tbl_rows=-1,  # Show all rows
        fmt_str_lengths=100,  # Increase string length display
        tbl_width_chars=1000  # Increase table width
    ):
        logger.info(f"Data quality checks for {data_name} with {get_number_of_rows(data)} rows dataset:\n{df_stats.__repr__()}")
