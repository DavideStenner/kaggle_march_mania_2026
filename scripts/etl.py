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
    from ncc.etl.gold.feature_builder import FeatureBuilder
    
    parser = argparse.ArgumentParser()

    parser.add_argument("-e", "--experiment", type=str, required=True, help="Experiment name or ID")
    parser.add_argument("-sb", "--skip_bronze", action="store_true", help="Skip bronze ingestion step")
    parser.add_argument("-ss", "--skip_silver", action="store_true", help="Skip silver transformation step")
    parser.add_argument("-sg", "--skip_gold", action="store_true", help="Skip gold transformation step")
    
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
        transformer.process_submission(
            bronze_folder=os.environ['BRONZE_FOLDER'],
            silver_folder=os.environ['SILVER_FOLDER'],
            submission_file_name=os.environ['SUBMISSION_FILE_NAME']
        )
        
    if not args.skip_gold:
        logger.info("Starting gold transformation step")
        gold_transformer = FeatureBuilder()
        gold_transformer.process(
            silver_folder=os.environ['SILVER_FOLDER'],
            gold_folder=os.path.join(experiment_path, os.environ['GOLD_FOLDER']),
            strategy=os.getenv("GOLD_STRATEGY", "default"),
            num_fold=int(os.getenv("NUM_FOLD", "5")),
            embargo=int(os.getenv("EMBARGO", "1"))
        )
        gold_transformer.process_submission(
            silver_folder=os.environ['SILVER_FOLDER'],
            gold_folder=os.path.join(experiment_path, os.environ['GOLD_FOLDER']),
            submission_file_name=os.environ['SUBMISSION_FILE_NAME'],
            strategy=os.getenv("GOLD_STRATEGY", "default")
        )