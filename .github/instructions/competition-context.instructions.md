---
description: "Use when suggesting features, analyzing NCAA basketball patterns, or reasoning about what drives tournament outcomes. Contains domain knowledge about the March Mania competition, available datasets, and what features historically matter."
---

# NCAA March Mania 2026 — Competition Context

## Competition Goal
Predict the probability that the lower-seed TeamID beats the upper-seed TeamID for every possible game pairing in the NCAA Division I men's and women's tournaments. Output is Pr(team1 beats team2) as a float [0,1]. Scored by log-loss.

## Key Insight: What Drives Outcomes
- **Seeding** is the single strongest predictor (~75% accuracy with seed diff alone).
- **Efficiency ratings** (OffRtg, DefRtg, NetRtg) outperform raw stats.
- **Momentum** (rolling season averages, recent form) matters more than single-game stats.
- **Elo ratings** capture cumulative strength better than win/loss records alone.
- **Coaching stability** (NumCoachesPerSeason) is a proxy for team culture and systems.
- **Conference strength** (ConfAbbrev) signals schedule difficulty.
- Women's and Men's data behave differently — model jointly but with Gender as a feature.

## Available Raw Files (data/march-machine-learning-mania-2026/)
| File | Content |
|------|---------|
| MRegularSeasonDetailedResults.csv / WRegularSeasonDetailedResults.csv | Box-score stats per game |
| MNCAATourneyDetailedResults.csv / WNCAATourneyDetailedResults.csv | Tournament box-score stats |
| MNCAATourneySeeds.csv / WNCAATourneySeeds.csv | Seeds per team per season |
| MMasseyOrdinals.csv | 3rd-party power rankings (Massey, KenPom, etc.) by system+day |
| MTeamCoaches.csv | Coach assignments by season+day |
| MTeamConferences.csv / WTeamConferences.csv | Conference membership per season |
| MSeasons.csv / WSeasons.csv | Season metadata (DayZero) |
| MConferenceTourneyGames.csv / WConferenceTourneyGames.csv | Conference tournament results |
| MSecondaryTourneyCompactResults.csv | NIT, CBI, CIT results |
| SampleSubmissionStage1.csv / SampleSubmissionStage2.csv | Required output format |

## Silver Dataset — Available Columns
All features in `.github/silver_dataset_columns.md` are pre-computed and ready for gold-layer feature engineering. Key groups:

- **Rolling season means**: `{upper|lower}_{stat}_rolmean_season` for every box-score stat
- **Differentials**: `{stat}_rolmean_season_diff` = upper - lower rolling mean
- **Efficiency**: OffRtg, DefRtg, NetRtg, TS, eFG, Poss per team
- **Elo**: `upper_team_elo`, `lower_team_elo`, `Elo_diff`
- **Seed**: `upper_team_Seed`, `lower_team_Seed`, `Seed_diff`
- **Season type**: `SeasonType` = 'Regular' or 'NCAA'

## Good Feature Engineering Directions
1. **Strength-of-schedule proxies** — average opponent NetRtg faced this season
2. **Massey ordinal rankings** — aggregate/average external ranking systems per team+day
3. **Late-season form** — rolling stats over last N games (e.g., last 10 regular season games)
4. **Conference tournament performance** — binary flag or round reached before NCAA tourney
5. **Head-to-head history** — did these teams meet in regular season, what was the result?
6. **Home/away split** — team performance when neutral vs home (tourney is always neutral)
7. **Blowout tendency** — std dev of score margin as volatility signal
8. **Free throw rate under pressure** — FTRate late in season as clutch proxy
9. **Pace differential** — Poss_diff predicts style mismatch
10. **Coaching tenure** — seasons current coach has been in place as stability signal

## Gold Layer Conventions
- New strategies register via `GoldTransformationSelector.register("name", ClassName)`.
- Class lives in `src/ncc/etl/gold/transformations/` and imports in `__init__.py`.
- Strategy name passed as `-s` / `--strategy` to `scripts/etl.py` (via `GOLD_STRATEGY` env var).
- `process()` returns `(gold_df: pl.DataFrame, feature_dict: FeatureDict)`.
- `FeatureDict` must declare `feature_list`, `categorical_list`, `numerical_list`, `target_list`, `index_col_list`, `fold_col`.
- Do NOT change row count inside `process()` — assertion enforced downstream.
- Use Polars (not pandas). Avoid Python loops over rows; use `.with_columns()` / `.join()`.
