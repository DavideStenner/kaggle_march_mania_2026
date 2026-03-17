#!/usr/bin/env python3
import os
import subprocess
import sys
import logging
import argparse

from dotenv import load_dotenv
from pathlib import Path

from ncc.utils.logger import setup_logger

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_PARAMS_PATH_DICT = {
    "lightgbm": "params/lightgbm_params.json",
    "xgboost": "params/xgboost_params.json"
}
class Orchestrator:
    script_mapping: dict[str, str] = {
        "create_experiment": "scripts/create_experiment.py",
        "ingestion": "scripts/etl.py",
        "train": "scripts/train.py",
        "inference": "scripts/inference.py",
    }

    def __init__(self, experiment: str):
        self.experiment = experiment
        self.python = self._get_python_path()
        self.skip_steps = self._resolve_skip_steps()

    def _get_python_path(self) -> Path:
        if sys.platform == "win32":
            return Path(".venv/Scripts/python.exe")
        return Path(".venv/bin/python")

    def _resolve_skip_steps(self) -> set[str]:
        skip = {
            script
            for script in self.script_mapping
            if os.getenv(f"SKIP_{script.upper()}", "0") == "1"
        }
        logger.info(f"Steps to skip: {skip or 'none'}")
        return skip

    def run_step(self, script: str, *extra_args: str) -> None:
        if script in self.skip_steps:
            logger.info(f"Skipping: {script}")
            return

        cmd = [
            str(self.python),
            self.script_mapping[script],
            "--experiment", self.experiment,
            *extra_args,
        ]

        logger.info(f"\n{'='*60}\n Starting: {script}\n{'='*60}")
        logger.debug(f"Running: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True)
            logger.info(f"Completed: {script}\n")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed: {script} with exit code {e.returncode}")
            raise

    def run(self) -> None:
        self.run_step("create_experiment")
        
        args_etl = []
        
        if os.getenv("SKIP_BRONZE", "0") == "1":
            args_etl.append("-sb")
        
        if os.getenv("SKIP_SILVER", "0") == "1":
            args_etl.append("-ss")
            
        self.run_step(
            "ingestion",
            *args_etl
        )

        self.run_step(
            "train",
            "-m", os.getenv("MODEL_NAME", "lightgbm"),
            "-nf", os.getenv("N_FOLD", "5"),
            "-le", os.getenv("LOG_EVALUATION", "10"),
        )
        #TODO CALCULATE FINAL SUBMISSION TRAINING ON ALL DATA
        self.run_step(
            "inference",
            "-m", os.getenv("MODEL_NAME", "lightgbm"),
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--experiment", required=True, help="Experiment name")
    args = parser.parse_args()

    experiment = args.experiment

    os.makedirs(os.path.join('experiments', experiment), exist_ok=True)
    os.makedirs(os.path.join('experiments', experiment, 'logs'), exist_ok=True)

    setup_logger(experiment, "orchestrator.log")

    if os.getenv("DEBUG", "0") == "1":
        logging.getLogger(__name__).setLevel(logging.DEBUG)

    logger.info(f"Starting orchestration for experiment: {experiment}")
    logger.info(f"On stage {os.getenv('PROJECT_STAGE', 'stage_2')}")
    
    orchestrator = Orchestrator(experiment)
    orchestrator.run()
    
    logger.info(f"{experiment} orchestration completed.")


if __name__ == "__main__":
    main()