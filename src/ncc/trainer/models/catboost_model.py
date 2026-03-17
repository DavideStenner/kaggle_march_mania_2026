import gc
import os
import json
import logging

import catboost as cb
import numpy as np
import polars as pl

from .base_model import BaseModel

from typing import Any, ClassVar
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

class brier_score():
    def is_max_optimal(self):
        return False

    def evaluate(self, approxes, target, weight):
        assert len(approxes) == 1
        assert len(target) == len(approxes[0])

        labels = np.array(target).astype(int)
        logits = np.array(approxes[0])
        probs = 1 / (1 + np.exp(-logits))
        
        score_ = np.mean((probs - labels) ** 2)
        
        return score_, 1

    def get_final_error(self, error, weight):
        return error


class CatBoostModel(BaseModel):
    progress_list: list[dict]
    model_list: list[cb.CatBoost]
    MODEL_NAME: ClassVar[str] = 'CatBoostModel'
    model_all: cb.CatBoost
    
    def __init__(self, params_model: dict, n_fold: int, log_evaluation: int, experiment_path: str):
        self.n_round = params_model.pop('n_round')
        params_model['iterations'] = self.n_round
        params_model['verbose'] = log_evaluation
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
            
            fold_data = (
                fold_data
                .with_columns(
                    pl.col(self.feature_dict['categorical_list']).cast(pl.Utf8)
                )
            )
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
            
            train_matrix = cb.Pool(
                data=train_filtered.select(self.feature_dict['feature_list']).collect().to_pandas(),
                label=train_filtered.select(self.feature_dict['target_list']).collect().to_pandas(),
                feature_names=self.feature_dict['feature_list'],
                cat_features=self.feature_dict['categorical_list']
            )
            
            valid_matrix = cb.Pool(
                data=valid_filtered.select(self.feature_dict['feature_list']).collect().to_pandas(),
                label=valid_filtered.select(self.feature_dict['target_list']).collect().to_pandas(),
                feature_names=self.feature_dict['feature_list'],
                cat_features=self.feature_dict['categorical_list']
            )
            valid_sets = [valid_matrix]
            valid_names = ['valid']
            
            if os.environ['PROJECT_STAGE'] == 'stage_1':
                logger.info("Loading test data for stage 1")
                test_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'test')

                test_matrix = cb.Pool(
                    data=test_data.select(self.feature_dict['feature_list']).collect().to_pandas(),
                    label=test_data.select(self.feature_dict['target_list']).collect().to_pandas(),
                    feature_names=self.feature_dict['feature_list'],
                    cat_features=self.feature_dict['categorical_list']
                )
                valid_sets.append(test_matrix)
                valid_names.append('test')

            logger.info('Start training')
            model = cb.CatBoostClassifier(
                **self.params,
                allow_writing_files=False, use_best_model=False,
                eval_metric=brier_score(),
            )

            model.fit(
                train_matrix,
                eval_set=valid_sets,
                metric_period=1,
            )

            model.save_model(
                os.path.join(
                    self.experiment_path,
                    'models', self.MODEL_NAME,
                    f'ctb_{fold_}.cbm'
                )
            )
            self.model_list.append(model)
            self.progress_list.append(model.get_evals_result())

            del train_matrix, valid_matrix
            
            if os.environ['PROJECT_STAGE'] == 'stage_1':
                del test_matrix #type: ignore
            
            _ = gc.collect()
    
    def train_full(self, gold_path: str, feature_info_path: str) -> None:
        with open(feature_info_path, 'r') as f:
            self.feature_dict = json.load(f)
        
        with open(os.path.join(self.experiment_path, 'models', self.MODEL_NAME, 'best_result.json'), 'r') as f:
            best_result = json.load(f)

        logger.info(f"Starting training on all data")
        
        train_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'train')
        training_kwargs: dict[str, Any] = {}
        
        if os.environ['PROJECT_STAGE'] == 'stage_1':
            #check on test set

            logger.info('Collecting dataset')
            
            test_data = pl.scan_parquet(gold_path).filter(pl.col('train_stage') == 'test')

            test_matrix = cb.Pool(
                data=test_data.select(self.feature_dict['feature_list']).collect().to_pandas(),
                label=test_data.select(self.feature_dict['target_list']).collect().to_pandas(),
                feature_names=self.feature_dict['feature_list'],
                cat_features=self.feature_dict['categorical_list']
            )
            training_kwargs = {
                'eval_set': [test_matrix],
            }
        elif os.environ['PROJECT_STAGE'] == 'stage_2':
            logger.info(f'Starting training on all data without validation set and using {best_result["best_epoch"]}')
            
        train_rows = train_data.select(pl.count()).collect().item()
        
        logger.info(f'{train_rows} train rows; {len(self.feature_dict["feature_list"])} feature')
        
        if any(col in self.feature_dict['feature_list'] for col in self.feature_dict['index_col_list']):
            raise ValueError(f"Index column '{self.feature_dict['index_col_list']}' should not be in feature list.")
        
        if any(target in self.feature_dict['feature_list'] for target in self.feature_dict['target_list']):
            raise ValueError(f"Target column '{self.feature_dict['target_list'][0]}' should not be in feature list.")
        
        train_matrix = cb.Pool(
            data=train_data.select(self.feature_dict['feature_list']).collect().to_pandas(),
            label=train_data.select(self.feature_dict['target_list']).collect().to_pandas(),
            feature_names=self.feature_dict['feature_list'],
            cat_features=self.feature_dict['categorical_list']
        )
        

        logger.info('Start training')
        model = cb.CatBoostClassifier(
            **self.params,
            allow_writing_files=False, use_best_model=False,
            eval_metric=brier_score(),
        )

        model.fit(
            train_matrix,
            metric_period=1,
            **training_kwargs
        )

        model.save_model(
            os.path.join(
                self.experiment_path,
                'models', self.MODEL_NAME,
                f'model_full.cbm'
            )
        )

        self.model_all = model

    def predict(self, data: pl.DataFrame, model: cb.CatBoostClassifier, num_iteration: int) -> NDArray[np.float64]:
        data_feature = (
            data
            .select(
                self.feature_dict['feature_list']
            )
            .with_columns(
                pl.col(self.feature_dict['categorical_list']).cast(pl.Utf8)
            )
            .to_pandas()
        )
        return model.predict_proba(data_feature, ntree_end=num_iteration)[:, 1]  # type: ignore

    def get_feature_importance(self, iteration: int) -> pl.DataFrame:
        # Collect feature importances from all folds
        importance_data: dict[str, Any] = {
            'feature': self.feature_dict['feature_list']
        }
        
        for fold_, model in enumerate(self.model_list):
            temp_model = model.copy()
            temp_model.shrink(ntree_end=iteration)
            importance_data[f'fold_{fold_}'] = temp_model.feature_importances_
            del temp_model
            _ = gc.collect()
            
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
        return True
    
    def get_iteration_scores(self) -> pl.DataFrame:
        progress_dict = {
            'time': range(self.n_round),
        }
        if os.environ["PROJECT_STAGE"] == "stage_1":
            valid_label = 'validation_0'
        else:
            valid_label = 'validation'
            
        list_metric = self.progress_list[0][valid_label].keys()
        
        for metric_ in list_metric:
            progress_dict.update(
                {
                    f"{metric_}_fold_{i}": self.progress_list[i][valid_label][metric_]
                    for i in range(self.n_fold)
                }
            )
            if os.environ['PROJECT_STAGE'] == 'stage_1':
                progress_dict.update(
                    {
                        f"{metric_}_test_fold_{i}": self.progress_list[i]['validation_1'][metric_]
                        for i in range(self.n_fold)
                    }
                )
                
        progress_df = pl.DataFrame(progress_dict)
        
        for metric_ in list_metric:
            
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