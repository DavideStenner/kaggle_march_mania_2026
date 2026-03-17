import gc
import os
import json
import joblib
import logging

import numpy as np
import polars as pl

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer

from .base_model import BaseModel

from typing import Any, ClassVar
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

def brier_score(preds: NDArray[np.float64], target: NDArray[np.float64]):
    brier_score = (np.mean((preds - target) ** 2))
    return 'brier_score', brier_score, False  # False = lower is better

class LogisticRegressionModel(BaseModel):
    progress_list: list[dict]
    model_list: list[Pipeline]
    MODEL_NAME: ClassVar[str] = 'LogisticRegression'
    model_all: Pipeline
    
    def __init__(self, params_model: dict, n_fold: int, log_evaluation: int, experiment_path: str):
        self.params = params_model

        self.n_fold = n_fold
        self.log_evaluation = log_evaluation
        self.experiment_path = experiment_path
        self.progress_list = []
        self.model_list = []
        os.makedirs(
            os.path.join(self.experiment_path, 'models', self.MODEL_NAME),
            exist_ok=True
        )

    def _get_model_pipeline(self) -> Pipeline:
        preprocessor = ColumnTransformer([
            ('num', 'passthrough', self.feature_dict['numerical_list']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), self.feature_dict['categorical_list'])
        ])

        model_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('scaler', StandardScaler()),
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('model', LogisticRegression())
        ])
        return model_pipeline
    
    def access_fold(self, gold_path: str, fold_: int) -> pl.LazyFrame:
        if os.environ['PROJECT_STAGE'] == 'stage_1':
            logger.info("Accessing fold data for stage 1")
            fold_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'train')
            
        elif os.environ['PROJECT_STAGE'] == 'stage_2':
            fold_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'train')
        
        else:
            raise ValueError(f"Invalid PROJECT_STAGE: {os.environ['PROJECT_STAGE']}") 
        
        fold_data = fold_data.with_columns(
            (
                pl.col('fold_info').str.split(', ')
                .list.get(fold_).alias('current_fold')
            )
        )
        return fold_data

    def train(self, gold_path: str, feature_info_path: str) -> None:
        
        with open(feature_info_path, 'r') as f:
            self.feature_dict = json.load(f)
        
        logger.info(f"Feature dict loaded with {len(self.feature_dict['feature_list'])} features, "
                    f"{len(self.feature_dict['categorical_list'])} categorical features, "
                    f"{len(self.feature_dict['target_list'])} target features, "
                    f"and index columns '{self.feature_dict['index_col_list']}'.")
        logger.info(f"Starting training with {self.n_fold} folds and parameters:\n\n{json.dumps(self.params, indent=4)}")
        
        for fold_ in range(self.n_fold):
            logger.info(f'\n\nStarting fold {fold_}\n\n\n')
            
            logger.info('Collecting dataset')
            fold_data = self.access_fold(gold_path=gold_path, fold_=fold_)
            
            train_filtered = fold_data.filter(
                (pl.col('current_fold') == 't')
            )
            valid_filtered = fold_data.filter(
                (pl.col('current_fold') == 'v')
            )
            
            train_rows = train_filtered.select(pl.count()).collect().item()
            valid_rows = valid_filtered.select(pl.count()).collect().item()
            
            logger.info(f'{train_rows} train rows; {valid_rows} valid rows; {len(self.feature_dict["feature_list"])} feature')
            
            if any(col in self.feature_dict['feature_list'] for col in self.feature_dict['index_col_list']):
                raise ValueError(f"Index column '{self.feature_dict['index_col_list']}' should not be in feature list.")
            
            if any(target in self.feature_dict['feature_list'] for target in self.feature_dict['target_list']):
                raise ValueError(f"Target column '{self.feature_dict['target_list'][0]}' should not be in feature list.")

            logger.info('Start training')


            model_pipeline = self._get_model_pipeline()
            
            model_pipeline.fit(
                train_filtered.select(self.feature_dict['feature_list']).collect().to_pandas(), 
                train_filtered.select(self.feature_dict['target_list']).collect().to_numpy().reshape((-1))
            )

            score_validation = brier_score(
                model_pipeline.predict_proba(
                    valid_filtered.select(self.feature_dict['feature_list']).collect().to_pandas()
                )[:, 1],
                valid_filtered.select(self.feature_dict['target_list']).collect().to_numpy().reshape((-1))
            )[1]
            
            progress = {
                'valid': {'brier_score': score_validation}
            }
            if os.environ['PROJECT_STAGE'] == 'stage_1':
                logger.info("Loading test data for stage 1")
                test_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'test')

                score_test = brier_score(
                    model_pipeline.predict_proba(
                        test_data.select(self.feature_dict['feature_list']).collect().to_pandas()
                    )[:, 1],
                    test_data.select(self.feature_dict['target_list']).collect().to_numpy().reshape((-1))
                )[1]
                
                progress['test'] = {'brier_score': score_test}
            
            joblib.dump(
                model_pipeline, 
                os.path.join(
                    self.experiment_path,
                    'models', self.MODEL_NAME,
                    f'lgb_{fold_}.txt'
                )
            )

            self.model_list.append(model_pipeline)
            self.progress_list.append(progress)
            
            _ = gc.collect()
    
    def train_full(self, gold_path: str, feature_info_path: str) -> None:
        with open(feature_info_path, 'r') as f:
            self.feature_dict = json.load(f)
        
        with open(os.path.join(self.experiment_path, 'models', self.MODEL_NAME, 'best_result.json'), 'r') as f:
            best_result = json.load(f)

        logger.info(f"Starting training on all data")
        
        train_data = pl.scan_parquet(gold_path)
                    
        train_rows = train_data.select(pl.count()).collect().item()
        
        logger.info(f'{train_rows} train rows; {len(self.feature_dict["feature_list"])} feature')
        
        if any(col in self.feature_dict['feature_list'] for col in self.feature_dict['index_col_list']):
            raise ValueError(f"Index column '{self.feature_dict['index_col_list']}' should not be in feature list.")
        
        if any(target in self.feature_dict['feature_list'] for target in self.feature_dict['target_list']):
            raise ValueError(f"Target column '{self.feature_dict['target_list'][0]}' should not be in feature list.")
        
        model_pipeline = self._get_model_pipeline()

        if os.environ['PROJECT_STAGE'] == 'stage_1':
            #check on test set
            logger.info('Collecting dataset')
            
            train_data = train_data.filter(pl.col('train_stage') == 'train')
            test_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'test')

            model_pipeline.fit(
                train_data.select(self.feature_dict['feature_list']).collect().to_pandas(), 
                train_data.select(self.feature_dict['target_list']).collect().to_numpy().reshape((-1))
            )
            
            score_validation = brier_score(
                model_pipeline.predict_proba(
                    test_data.select(self.feature_dict['feature_list']).collect().to_pandas()
                )[:, 1],
                test_data.select(self.feature_dict['target_list']).collect().to_numpy().reshape((-1))
            )[1]
            logger.info(f'Validation Brier Score on test set: {score_validation:.6f}')

        elif os.environ['PROJECT_STAGE'] == 'stage_2':
            logger.info(f'Starting training on all data without validation set and using {best_result["best_epoch"]}')

        joblib.dump(
            model_pipeline, 
            os.path.join(
                self.experiment_path,
                'models', self.MODEL_NAME,
                f'model_full.txt'
            )
        )

        self.model_all = model_pipeline

    def predict(self, data: pl.DataFrame, model: Pipeline, num_iteration: int) -> NDArray[np.float64]:
        return model.predict_proba(data.select(self.feature_dict['feature_list']).to_pandas())  # type: ignore

    def get_feature_importance(self, iteration: int) -> pl.DataFrame:
        # Collect feature importances from all folds
        importance_data: dict[str, Any] = {
            'feature': self.model_list[0].named_steps['preprocessor'].get_feature_names_out()  # type: ignore
        }
        for fold_, model_pipeline in enumerate(self.model_list):
            #TODO FIX
            importance_data[f'fold_{fold_}'] = model_pipeline.named_steps['model'].coef_[0][:len(importance_data['feature'])]  # type: ignore

        # Create Polars DataFrame
        feature_importances = pl.DataFrame(importance_data)
        
        # Calculate average across folds
        feature_importances = feature_importances.with_columns(
            pl.mean_horizontal([f'fold_{fold_}' for fold_ in range(self.n_fold)])
            .alias('average')
        )
        
        # Select feature and average columns, sort by average descending
        feature_importances = (
            feature_importances
            .select(['feature', 'average'])
            .with_columns(
                pl.col('feature').cast(pl.Utf8)
            )
            .sort('average', descending=True)
        )
        return feature_importances
    
    def has_iteration_scores(self) -> bool:
        return False
    
    def get_iteration_scores(self) -> pl.DataFrame:
        progress_dict = {
            'time': range(1),
        }
        metric_list = list(self.progress_list[0]['valid'].keys())
        
        for i in range(self.n_fold):
            progress_dict.update(
                {
                    f"{metric}_fold_{i}": self.progress_list[i]['valid'][metric]
                    for metric in metric_list
                }
            )
            if os.environ['PROJECT_STAGE'] == 'stage_1':
                progress_dict.update(
                    {
                        f"{metric}_test_fold_{i}": self.progress_list[i]['test'][metric]
                        for metric in metric_list
                    }
                )
        progress_df = pl.DataFrame(progress_dict)
        
        for metric_ in metric_list:
            
            progress_df = progress_df.with_columns(
                pl.mean_horizontal([f'{metric_}_fold_{i}' for i in range(self.n_fold)]).alias(f"average_{metric_}"),
                pl.concat_list([f'{metric_}_fold_{i}' for i in range(self.n_fold)]).list.std().alias(f"std_{metric_}")
            )
            if os.environ['PROJECT_STAGE'] == 'stage_1':
                progress_df = progress_df.with_columns(
                    pl.mean_horizontal([f'{metric_}_test_fold_{i}' for i in range(self.n_fold)]).alias(f"average_{metric_}_test"),
                    pl.concat_list([f'{metric_}_test_fold_{i}' for i in range(self.n_fold)]).list.std().alias(f"std_{metric_}_test")
                )
            
        return progress_df