import logging
import os
import json

from dotenv import load_dotenv

from ncc.utils.logger import setup_logger

load_dotenv()

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    import argparse
    from ncc.trainer.trainer import Trainer
    
    parser = argparse.ArgumentParser(description="Train machine learning model for March Madness prediction")

    parser.add_argument("-e", "--experiment", type=str, required=True, help="Experiment name or ID")
    parser.add_argument("-m", "--model", type=str, default="lightgbm", help="Model name (default: lightgbm)")
    parser.add_argument("-p", "--params", type=str, required=True, help="Path to model parameters JSON file")
    parser.add_argument("-nf", "--n_fold", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    parser.add_argument("-le", "--log_evaluation", type=int, default=50, help="Logging evaluation interval (default: 50)")
    parser.add_argument("-me", "--metric", type=str, default="binary_logloss", help="Evaluation metric (default: binary_logloss)")
    
    args = parser.parse_args()

    setup_logger(experiment=args.experiment, filename="train.log")
    
    # Folder structure
    experiment_path: str = os.path.join('experiments', args.experiment)
    gold_path: str = os.path.join(experiment_path, os.environ['GOLD_FOLDER'], 'gold_dataset.parquet')
    feature_info_path: str = os.path.join(experiment_path, os.environ['GOLD_FOLDER'], 'feature_dict.json')
        
    # Load model parameters
    logger.info(f"Loading model parameters from {args.params}")
    
    with open(args.params, 'r') as f:
        params_model = json.load(f)
    
    logger.info(f"Model parameters loaded: {json.dumps(params_model, indent=4)}")
    
    # Validate paths
    if not os.path.exists(gold_path):
        raise FileNotFoundError(f"Gold data not found at {gold_path}. Please run ETL pipeline first.")
    
    if not os.path.exists(feature_info_path):
        raise FileNotFoundError(f"Feature info not found at {feature_info_path}. Please run ETL pipeline first.")
    
    logger.info(f"Starting training pipeline for experiment: {args.experiment}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Number of folds: {args.n_fold}")
    logger.info(f"Evaluation metric: {args.metric}")
    
    # Initialize and run trainer
    trainer = Trainer(
        model_name=args.model,
        params_model=params_model,
        n_fold=args.n_fold,
        log_evaluation=args.log_evaluation,
        experiment_path=experiment_path,
        metric=args.metric
    )
    
    trainer.run(
        gold_path=gold_path,
        feature_info_path=feature_info_path
    )
    
    logger.info("Training pipeline completed successfully!")