import argparse
import logging
import os
import json

from dotenv import load_dotenv

from ncc.trainer.models.udf_model import UDF_BASE_MODEL
from ncc.utils.logger import setup_logger
from ncc.trainer.trainer import Trainer

load_dotenv()

logger = logging.getLogger(__name__)

def main(experiment: str, model_name: str, n_fold: int, log_evaluation: int) -> None:

    # Folder structure
    experiment_path: str = os.path.join('experiments', experiment)
    gold_path: str = os.path.join(experiment_path, os.environ['GOLD_FOLDER'], 'gold_dataset.parquet')
    feature_info_path: str = os.path.join(experiment_path, os.environ['GOLD_FOLDER'], 'feature_dict.json')
        
    # Load model parameters
    if model_name in UDF_BASE_MODEL.keys():
        logger.info(f"Model '{model_name}' is a UDF model. Using default parameters for UDF models.")
        params_model = {}  # Use default parameters for UDF models

        with open(os.path.join("params", f"{UDF_BASE_MODEL[model_name]}_params.json"), 'r') as f:
            params_model = json.load(f)
    
    else:
        logger.info(f"Loading model parameters from {os.path.join('params', f'{model_name}_params.json')}")
    
        with open(os.path.join("params", f"{model_name}_params.json"), 'r') as f:
            params_model = json.load(f)
    
    logger.info(f"Model parameters loaded: {json.dumps(params_model, indent=4)}")
    
    # Validate paths
    if not os.path.exists(gold_path):
        raise FileNotFoundError(f"Gold data not found at {gold_path}. Please run ETL pipeline first.")
    
    if not os.path.exists(feature_info_path):
        raise FileNotFoundError(f"Feature info not found at {feature_info_path}. Please run ETL pipeline first.")
    
    logger.info(f"Starting training pipeline for experiment: {experiment}")
    logger.info(f"Model: {model_name}")
    logger.info(f"Number of folds: {n_fold}")
    
    # Initialize and run trainer
    trainer = Trainer(
        model_name=model_name,
        params_model=params_model,
        n_fold=n_fold,
        log_evaluation=log_evaluation,
        experiment_path=experiment_path,
    )
    
    trainer.run(
        gold_path=gold_path,
        feature_info_path=feature_info_path
    )
    
    logger.info("Training pipeline completed successfully!")
    
if __name__ == "__main__":
    import argparse
    from ncc.trainer.trainer import Trainer
    
    parser = argparse.ArgumentParser(description="Train machine learning model for March Madness prediction")

    parser.add_argument("-e", "--experiment", type=str, required=True, help="Experiment name or ID")
    parser.add_argument("-m", "--model", type=str, default=None, help="Model name (default: lightgbm)")
    parser.add_argument("-nf", "--n_fold", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    parser.add_argument("-le", "--log_evaluation", type=int, default=50, help="Logging evaluation interval (default: 50)")
    
    args = parser.parse_args()

    setup_logger(experiment=args.experiment, filename="train.log")
    
    if args.model is None or args.model.strip() == "":
        from ncc.trainer.model_factory import ModelFactory
        available_models = [model for model in ModelFactory.list_models() if '_' in model]  # Only include UDF models
        logger.info(f"No model specified. Using all models: {available_models}")
        args.model = ",".join(available_models)
        
    model_list = [model.strip() for model in args.model.split(",")]
    logger.info(f"Models to train: {model_list}")
    
    for model in args.model.split(","):
        
        logger.info(f"Starting training for model: {model.strip()}")
        
        main(
            experiment=args.experiment,
            model_name=model.strip(),
            n_fold=args.n_fold,
            log_evaluation=args.log_evaluation
        )