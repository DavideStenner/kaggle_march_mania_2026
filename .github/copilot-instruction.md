# Copilot Instruction: Feature Engineering Loop

## Purpose
Automate iterative feature engineering, ETL code generation, pipeline execution, and evaluation for NCAA March Madness prediction using LLMs.

## Workflow
1. Suggest new features based on silver dataset and competition context.
2. Generate a new ETL class implementing these features.
3. Run pipeline: `python main.py -e=NAME_TEST -s=FEATURE_STRATEGY NAME`.
4. Evaluate results from `experiments/{NAME_TEST}/model/LightGBMModel/best_score.json`.
5. Report and iterate.

## Naming Conventions
- ETL class: `FeatureStrategy{N}`
- Experiment: `feature_exp_{N}`

## References
- Silver dataset: .github/silver_dataset_columns.md
- Competition context: see .github/competition_context.md
