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


class Orchestrator:
    script_mapping: dict[str, str] = {}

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
        self.run_step("ingestion")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="Experiment name")
    args = parser.parse_args()

    experiment = args.experiment

    os.makedirs(os.path.join("experiments", experiment, "logs"), exist_ok=True)
    setup_logger(experiment, "orchestrator.log")

    if os.getenv("DEBUG", "0") == "1":
        logging.getLogger(__name__).setLevel(logging.DEBUG)

    logger.info(f"Starting orchestration for experiment: {experiment}")
    
    orchestrator = Orchestrator(experiment)
    orchestrator.run()
    
    logger.info(f"{experiment} orchestration completed.")


if __name__ == "__main__":
    main()