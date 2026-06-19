# Silver Dataset Documentation

This document describes the columns in the `silver_dataset` produced by the ETL pipeline in `src/ncc/etl/silver`. Each column is listed with its name, type, description, and calculation/source logic where applicable.

---

## Metadata Columns

| Column                | Type    | Description |
|-----------------------|---------|-------------|
| Season                | UInt16  | NCAA season year (e.g., 2023) |
| DayNum                | UInt8   | Day number within the season (offset from season start) |
| DayNumFeat            | UInt8   | Feature-engineered day number (may be same as DayNum) |
| SeasonType            | String  | 'Regular' or 'NCAA' (tournament) |
| Gender                | UInt8   | 0 = Men's, 1 = Women's |
| ID                    | String  | Unique match identifier: 'Season_lower_team_TeamID_upper_team_TeamID' |
| train_stage           | String  | Training stage marker (e.g., '__skip__', 'train') |

## Team Columns

For each match, teams are split into `lower_team_` and `upper_team_` (by TeamID). All stats below are duplicated for both prefixes.

| Column Prefix         | Type    | Description |
|----------------------|---------|-------------|
| lower_team_TeamID    | UInt16  | Team ID for the lower TeamID in the matchup |
| upper_team_TeamID    | UInt16  | Team ID for the higher TeamID in the matchup |
| lower_team_TeamName  | String  | Team name (categorical, encoded) |
| upper_team_TeamName  | String  | Team name (categorical, encoded) |
| lower_team_FirstD1Season | UInt16 | First season in Division I |
| upper_team_FirstD1Season | UInt16 | First season in Division I |
| lower_team_LastD1Season | UInt16 | Last season in Division I |
| upper_team_LastD1Season | UInt16 | Last season in Division I |
| lower_team_ConfAbbrev | UInt8   | Conference abbreviation (categorical, encoded) |
| upper_team_ConfAbbrev | UInt8   | Conference abbreviation (categorical, encoded) |
| lower_team_Seed      | Int16   | NCAA tournament seed (if available) |
| upper_team_Seed      | Int16   | NCAA tournament seed (if available) |

## Coach/Seasonal Columns

| Column Prefix         | Type    | Description |
|----------------------|---------|-------------|
| lower_team_NumRegularSeasonCoaches | UInt8 | Number of regular season coaches for the team |
| upper_team_NumRegularSeasonCoaches | UInt8 | Number of regular season coaches for the team |
| lower_team_RegularCoachChangeDayNum | UInt8 | Day number of last regular season coach change |
| upper_team_RegularCoachChangeDayNum | UInt8 | Day number of last regular season coach change |
| lower_team_NumCoachesPerSeason_PrevSeason | UInt8 | Number of coaches in previous season |
| upper_team_NumCoachesPerSeason_PrevSeason | UInt8 | Number of coaches in previous season |
| lower_team_ConsecutiveSeasons_PrevSeason | UInt8 | Consecutive seasons in Division I (previous season) |
| upper_team_ConsecutiveSeasons_PrevSeason | UInt8 | Consecutive seasons in Division I (previous season) |

## Match Statistics (per team)

All columns below are present for both `lower_` and `upper_` prefixes. For each, replace `X` with `lower_` or `upper_`.

| Column                | Type    | Description |
|-----------------------|---------|-------------|
| XFGM                  | Int16   | Field Goals Made |
| XFGA                  | Int16   | Field Goals Attempted |
| XFGM3                 | Int16   | 3-Point Field Goals Made |
| XFGA3                 | Int16   | 3-Point Field Goals Attempted |
| XFTM                  | Int16   | Free Throws Made |
| XFTA                  | Int16   | Free Throws Attempted |
| XOR                   | Int16   | Offensive Rebounds |
| XDR                   | Int16   | Defensive Rebounds |
| XAst                  | Int16   | Assists |
| XTO                   | Int16   | Turnovers |
| XStl                  | Int16   | Steals |
| XBlk                  | Int16   | Blocks |
| XPF                   | Int16   | Personal Fouls |
| XPoints               | Int16   | Points scored: 2*(FGM-FGM3) + 3*FGM3 + FTM |
| XRebounds             | Int16   | Total rebounds: OR + DR |
| XFGM2                 | Int16   | 2-Point Field Goals Made: FGM - FGM3 |
| XFGA2                 | Int16   | 2-Point Field Goals Attempted: FGA - FGA3 |
| XRebMargin            | Int16   | Rebound margin: (OR+DR) - (OppOR+OppDR) |
| XFGPerc               | Float32 | Field Goal %: FGM / FGA |
| XFG3Perc              | Float32 | 3-Point FG %: FGM3 / FGA3 |
| XFTPerc               | Float32 | Free Throw %: FTM / FTA |
| XFGM2Perc             | Float32 | 2-Point FG %: (FGM-FGM3) / (FGA-FGA3) |
| XeFG                  | Float32 | Effective FG %: (FGM + 0.5*FGM3) / FGA |
| XThreeRate            | Float32 | 3-Point Attempt Rate: FGA3 / FGA |
| XFTRate               | Float32 | Free Throw Rate: FTA / FGA |
| XTwoRate              | Float32 | 2-Point Attempt Rate: (FGA-FGA3) / FGA |
| XORRate               | Float32 | Offensive Rebound Rate: OR / (OR + OppDR) |
| XDRRate               | Float32 | Defensive Rebound Rate: DR / (DR + OppOR) |
| XASTRate              | Float32 | Assist Rate: Ast / FGM |
| XAST_TO               | Float32 | Assist-to-Turnover Ratio: Ast / TO |
| XTO_Rate              | Float32 | Turnover Rate: TO / Possessions |
| XTO_Margin            | Float32 | Turnover Margin: OppTO - TO |
| XPoss                 | Float32 | Estimated Possessions: FGA - OR + TO + 0.44*FTA |
| XTS                   | Float32 | True Shooting %: Points / (2*(FGA + 0.44*FTA)) |
| XOffRtg               | Float32 | Offensive Rating: 100 * Points / Possessions |
| XDefRtg               | Float32 | Defensive Rating: 100 * OppPoints / OppPossessions |
| XNetRtg               | Float32 | Net Rating: OffRtg - DefRtg |
| XScore                | Int16   | Team's score in the match |
| XNumOT                | Int16   | Number of overtime periods |

## Target

| Column    | Type  | Description |
|-----------|-------|-------------|
| target    | UInt8 | 1 if upper_team wins, 0 if lower_team wins |

---

### Notes
- All categorical columns (e.g., TeamName, ConfAbbrev) are integer-encoded.
- Nulls may appear in some columns for teams/seasons where data is unavailable (e.g., seeds for non-tournament games).
- All engineered features are calculated as described in the ETL code (see `src/ncc/etl/silver/calculations.py`).

---

This documentation is auto-generated from the ETL logic and may be updated as the pipeline evolves.
