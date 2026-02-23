import logging
import os

from dotenv import load_dotenv

from ncc.utils.logger import setup_logger

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_STRUCTURE = []

if __name__ == "__main__":
    import argparse
    from ncc.etl.bronze.ingestion import Ingestion
    from ncc.etl.silver.transformer import Transformer
    
    parser = argparse.ArgumentParser()

    parser.add_argument("-e", "--experiment", type=str, required=True, help="Experiment name or ID")
    parser.add_argument("-sb", "--skip_bronze", action="store_true", help="Skip bronze ingestion step")
    parser.add_argument("-ss", "--skip_silver", action="store_true", help="Skip silver transformation step")
    
    args = parser.parse_args()

    setup_logger(experiment=args.experiment, filename="etl.log")
    
    #folder
    experiment_path: str = os.path.join(
        'experiments', 
        args.experiment 
    )
    
    if not args.skip_bronze:
        logger.info("Starting bronze ingestion step")
        ingestor = Ingestion()
        ingestor.process(
            raw_folder=os.environ['RAW_FOLDER'],
            bronze_folder=os.environ['BRONZE_FOLDER']
        )

    if not args.skip_silver:
        logger.info("Starting silver transformation step")
        transformer = Transformer()
        transformer.process(
            bronze_folder=os.environ['BRONZE_FOLDER'],
            silver_folder=os.environ['SILVER_FOLDER'],
            category_folder=os.environ['CATEGORY_MAPPER_FOLDER']
        )