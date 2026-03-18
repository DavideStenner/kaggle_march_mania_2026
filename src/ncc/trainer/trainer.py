import os
import json
import logging

from ..etl.gold.transformations.base import FeatureDict
from .model_factory import ModelFactory
from .explainer import Explainer
from .models.base_model import BaseModel

logger = logging.getLogger(__name__)


class Trainer:
    """Main trainer class that handles model training and evaluation."""
    
    def __init__(
        self,
        model_name: str,
        params_model: dict,
        n_fold: int,
        log_evaluation: int,
        experiment_path: str,
    ):
        """
        Initialize the trainer.
        
        Args:
            model_name: Name of the model to use (e.g., 'lightgbm')
            params_model: Model hyperparameters
            n_fold: Number of folds for cross-validation
            log_evaluation: Logging interval for training
            experiment_path: Path to save experiment outputs
            metric: Metric to evaluate
        """
        self.model_name = model_name
        self.params_model = params_model
        self.n_fold = n_fold
        self.log_evaluation = log_evaluation
        self.experiment_path = experiment_path
        self.metric = 'brier_score'
        
        # Create necessary directories
        logger.info(f"Trainer initialized with model: {model_name}")
                    
    def run(self, gold_path: str, feature_info_path: str) -> None:
        """
        Run the complete training pipeline.
        
        Args:
            gold_path: Path to the gold data parquet file
            feature_info_path: Path to the feature info JSON file
            
        Returns:
            Dictionary containing best_epoch and best_score
        """
        # Step 1: Create model instance
        logger.info(f"Creating {self.model_name} model...")
        model: BaseModel = ModelFactory.get(
            name=self.model_name,
            params_model=self.params_model.copy(),
            n_fold=self.n_fold,
            log_evaluation=self.log_evaluation,
            experiment_path=self.experiment_path
        )

        with open(os.path.join(self.experiment_path, 'models', model.MODEL_NAME, 'params_model.json'), 'w') as f:
            json.dump(self.params_model, f, indent=4)

        # Step 2: Train the model
        with open(feature_info_path, 'r') as f:
            feature_dict: FeatureDict = json.load(f)
            
        logger.info("Starting model training...")
        model.train(gold_path=gold_path, feature_dict=feature_dict)
        logger.info("Model training completed.")
        
        # Step 3: Evaluate score
        logger.info("Evaluating model performance...")
        Explainer.init_folder(experiment_path=self.experiment_path, model_name=model.MODEL_NAME)
        best_result = Explainer.evaluate_score(model=model, metric=self.metric)
        
        # Save best result
        with open(os.path.join(self.experiment_path, 'models', model.MODEL_NAME, 'best_result.json'), 'w') as f:
            json.dump(best_result, f, indent=4)
            
        logger.info(f"Best result saved: {best_result}")
        
        # Step 4: Plot feature importance
        logger.info("Generating feature importance plot...")
        with open(feature_info_path, 'r') as f:
            feature_dict = json.load(f)
        
        Explainer.plot_feature_importance(
            model=model,
            feature_dict=feature_dict,
            iteration=best_result['best_epoch']
        )
        logger.info("Feature importance plot saved.")
        
        # Step 5: Plot training curves
        logger.info("Generating training curve plots...")
        
        Explainer.plot_training_curve(
            model=model,
            metric_to_eval=self.metric,
            best_epoch=best_result['best_epoch'],
            experiment_path=self.experiment_path
        )
                
        # Step 6: train on all data
        logger.info('Starting training on all data')        
        model.train_full(gold_path=gold_path, feature_dict=feature_dict)
        
        logger.info("Training pipeline completed successfully!")
        
        model.save_model()
        logger.info("Model saved successfully.")