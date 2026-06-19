# Copilot instructions — kaggle_march_mania_2026

Purpose
- Provide concise, repository-specific guidance so future Copilot sessions (or other assistants) can find entrypoints, concrete commands, and conventions without browsing many files.

Quick commands (concrete)
- Install (editable + dev extras):
  - Windows (PowerShell):
    - python -m venv .venv
    - .\.venv\Scripts\Activate.ps1
    - pip install -e .[dev]
  - Unix/macOS:
    - python -m venv .venv
    - source .venv/bin/activate
    - pip install -e .[dev]

- Download competition data (per README):
  - kaggle competitions download "march-machine-learning-mania-2026" -p data
  - unzip the downloaded files into data/

- Orchestration (runs create_experiment -> ETL -> train -> inference):
  - python main.py -e <EXPERIMENT_NAME>

- Run individual steps / scripts (all require -e/--experiment):
  - Create experiment folders: python scripts/create_experiment.py -e <EXPERIMENT_NAME>
  - ETL pipeline: python scripts/etl.py -e <EXPERIMENT_NAME> [-sb] [-ss] [-sg]
    - -sb / --skip_bronze, -ss / --skip_silver, -sg / --skip_gold
  - Train: python scripts/train.py -e <EXPERIMENT_NAME> -m <model1,model2> -nf 5 -le 10
    - -m/--model accepts comma-separated model names
  - Inference / ensemble: python scripts/inference.py -e <EXPERIMENT_NAME> [-m <model1,model2>]
  - Validate & submit: python scripts/submit.py -e <EXPERIMENT_NAME> -s <blend|model_all|stacked>
    - The submit script calls the kaggle CLI (kaggle CLI must be installed and configured)

Where outputs live (important file names)
- experiments/<EXPERIMENT_NAME>/
  - data/gold/: gold datasets and feature_dict.json
  - data/inference/: inference outputs and submissions (e.g., stacked_submission.csv, blend_submission.csv, model_all_submission.csv)
  - models/<MODEL_NAME>/: trained model artifacts; expect best_result.json (contains best_epoch)
  - logs/: per-script logs when LOG_FILE=1
- params/: model parameter JSONs (e.g., params/lightgbm_params.json)

High-level architecture (big picture)
- src/ncc is the core package. Main subpackages:
  - ncc.etl: bronze (ingestion) -> silver (transforms) -> gold (feature builder)
  - ncc.trainer: Trainer, ModelFactory, and model implementations (including UDF base models)
  - ncc.utils: logging utilities (setup_logger) and helpers
- scripts/ contains CLI wrappers that wire together package components and standardize experiment folder layout.
- experiments/ houses per-experiment artifacts (data, models, logs). create_experiment.py enforces the folder layout.
- Data flow: raw -> bronze -> silver -> gold -> train -> inference -> submission. PROJECT_STAGE (env var) toggles stage_1 vs stage_2 behavior in inference.

Key conventions and patterns
- Experiment-first workflow: every run uses an experiment name (-e / --experiment). Scripts assume experiments/<name> exists and write outputs there.
- Environment configuration: .env is used (dotenv). Important env vars seen across scripts:
  - RAW_FOLDER, BRONZE_FOLDER, SILVER_FOLDER, GOLD_FOLDER, CATEGORY_MAPPER_FOLDER
  - SUBMISSION_FILE_NAME, GOLD_STRATEGY, NUM_FOLD, EMBARGO
  - PROJECT_STAGE ("stage_1" or "stage_2") — affects inference behavior
  - MODEL_NAME, N_FOLD, LOG_EVALUATION (used by Orchestrator/train)
  - LOG_FILE=1 enables file logging; RESET_LOG_FILE=1 clears existing log file
- Virtualenv expectation: Orchestrator uses .venv/bin/python (Unix) or .venv/Scripts/python.exe (Windows). Use a local .venv per project.
- Model params: params/<model>_params.json are loaded by scripts/train.py. UDF models are listed in ncc.trainer.models.udf_model (UDF_BASE_MODEL).
- Naming expectations:
  - Trained model folders must match ModelFactory registry names; scripts look for experiments/<exp>/models/<MODEL_NAME>/best_result.json
  - Inference outputs use specific filenames (inference_oof.parquet, inference_test.parquet, inference_scores.json)
- CLI flags: many scripts accept comma-separated model lists (split on ","). When no model is provided, train/inference attempt to infer available models via ModelFactory.
- Logging: use ncc.utils.logger.setup_logger(experiment, filename) so logs go to experiments/<exp>/logs when enabled.

Entrypoints to check when generating code edits
- main.py (Orchestrator) — central runner wiring scripts together
- scripts/etl.py, scripts/train.py, scripts/inference.py, scripts/submit.py — concrete CLIs and expected args
- src/ncc/trainer (ModelFactory, Trainer, model implementations)
- params/ JSON files for parameter defaults

Notes for Copilot sessions
- Prefer modifying scripts via their CLI surface (keep -e/--experiment and skip flags intact).
- Avoid hardcoding absolute paths; use os.path.join(experiment_path, ...) and env vars for data folders.
- Respect model folder and best_result.json expectations when adding or loading models.
- When adding tests, place them under test/ with test_ prefixed functions so future assistants can find them easily.

LLM Feature Engineering Loop
- Purpose: automated iterative loop (suggest feature → implement ETL class → run pipeline → evaluate score).
- Invoke via prompt: type /feature-loop in chat (orchestrator agent drives the loop).
- Main orchestrator: .github/agents/orchestrator.agent.md (runs as agent mode, drives sub-agents below).
- Sub-agents (not user-invocable, called by orchestrator only):
  - feature-engineer-idea.agent.md — brainstorms and documents feature proposals into ideas/feature_strategy_{n}_summary.md; does NOT write code
  - feature-engineer-impl.agent.md — reads idea file, implements FeatureStrategy{N}Transformation, registers it, runs import test; retries up to 5 times on failure; writes attempt log to runs/feature_impl_{n}_log.md
  - pipeline-runner.agent.md — runs ETL (skip bronze/silver) → train → inference; writes run report to runs/{EXPERIMENT_NAME}_pipeline.md
  - score-evaluator.agent.md — reads best_result.json, compares vs baseline, emits KEEP/DISCARD/INVESTIGATE verdict; writes report to reports/{EXPERIMENT_NAME}_evaluation.md
- Orchestrator creates experiment folder (create_experiment.py) before calling feature-engineer-idea each iteration.
- Naming convention for loop artifacts:
  - Strategy class: FeatureStrategy{N}Transformation
  - Strategy name (selector key): feature_strategy_{n}
  - Experiment folder: feature_exp_{n}
  - Idea file: ideas/feature_strategy_{n}_summary.md
  - Impl log: runs/feature_impl_{n}_log.md
  - Pipeline report: runs/{EXPERIMENT_NAME}_pipeline.md
  - Evaluation report: reports/{EXPERIMENT_NAME}_evaluation.md
  - Loop summary: runs/orchestrator_loop_summary.md
- Error policy: all errors printed to CLI immediately with [ERROR][agent-name] prefix and one-sentence reason; also saved to relevant .md output file.
- Domain context and feature directions: .github/instructions/competition-context.instructions.md
- Gold class authoring rules: .github/instructions/gold-transformation.instructions.md
- Silver column reference: .github/silver_dataset_columns.md
- Score artifact: experiments/{EXP}/models/LightGBMModel/best_result.json (lower log-loss = better)
- GOLD_STRATEGY env var must be set to the strategy name before running ETL gold step.

---
Summary: created .github/copilot-instructions.md with concrete run commands, the big-picture architecture, and repository-specific conventions. Want any additions (e.g., CI workflow examples, test runner or linter recommendations, or coverage for a particular package/file)?