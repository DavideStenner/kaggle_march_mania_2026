import polars as pl

def get_cities(data: pl.DataFrame) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('CityID').cast(pl.UInt16),
        pl.col('City').cast(pl.Utf8),
        pl.col('State').cast(pl.Utf8),
    )

    return data

def identify_calculations(data: pl.DataFrame) -> pl.DataFrame:
    return data

def get_mconferencetourneygames(data: pl.DataFrame) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('ConfAbbrev').cast(pl.Utf8),
        pl.col('DayNum').cast(pl.UInt8),
        pl.col('WTeamID').cast(pl.UInt16),
        pl.col('LTeamID').cast(pl.UInt16)
    )
    return data

def get_mgamecities(data: pl.DataFrame) -> pl.DataFrame:
    data = data.with_columns(
        pl.col('Season').cast(pl.UInt16),
        pl.col('DayNum').cast(pl.UInt8),
        pl.col('WTeamID').cast(pl.UInt16),
        pl.col('LTeamID').cast(pl.UInt16),
        pl.col('CRType').cast(pl.Utf8),
        pl.col('CityID').cast(pl.UInt16),
    )
    return data