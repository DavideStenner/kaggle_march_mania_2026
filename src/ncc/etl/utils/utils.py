import polars as pl

from typing import Any, Union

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