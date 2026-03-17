import os
import logging

import polars as pl
import plotly.graph_objects as go

from typing import Union

from .models.base_model import BaseModel
from ..etl.gold.transformations.base import FeatureDict

import kaleido
#https://github.com/plotly/Kaleido/issues/402
kaleido.get_chrome_sync()

logger = logging.getLogger(__name__)

class Explainer:
    @staticmethod
    def init_folder(experiment_path: str, model_name: str) -> None:
        explanations_path = os.path.join(experiment_path, 'models', model_name, 'explanations')
        os.makedirs(explanations_path, exist_ok=True)
        
    @staticmethod
    def plot_curve(
            model: BaseModel,
            variable_to_plot: Union[str, list],  
            metric_to_eval: str,
            name_plot: str, 
            best_epoch:int,
            experiment_path: str
        ) -> None:
        
        if not model.has_iteration_scores():
            logger.warning(f"Model {model.MODEL_NAME} does not have iteration scores. Skipping curve plotting.")
            return
        
        progress_df = model.get_iteration_scores()

        if isinstance(variable_to_plot, str):
            variable_to_plot = [variable_to_plot]
                        
        melted_df = progress_df.select(['time'] + variable_to_plot).unpivot(
            index='time',
            on=variable_to_plot,
            variable_name='metric_fold',
            value_name=metric_to_eval
        )

        # Create figure
        fig = go.Figure()

        # Add a line for each metric_fold
        for metric_fold in melted_df['metric_fold'].unique().to_list():
            fold_data = melted_df.filter(pl.col('metric_fold') == metric_fold)
            fig.add_trace(go.Scatter(
                x=fold_data['time'].to_list(),
                y=fold_data[metric_to_eval].to_list(),
                mode='lines',
                name=metric_fold
            ))

        # Add vertical line at best_epoch
        fig.add_vline(
            x=best_epoch,
            line_dash="dash",
            line_color="blue"
        )

        # Update layout
        fig.update_layout(
            title=f"Training plot curve of {metric_to_eval}",
            xaxis_title="time",
            yaxis_title=metric_to_eval,
            width=1800,
            height=800
        )

        # Save as PNG
        fig.write_image(
            os.path.join(
                experiment_path, 'models', model.MODEL_NAME, 'explanations', f'{name_plot}.png'
            )
        )

    @staticmethod
    def plot_training_curve(
            model: BaseModel,
            metric_to_eval: str,
            best_epoch:int,
            experiment_path: str
        ) -> None:
        # Plot average metric curve
        Explainer.plot_curve(
            model=model,
            variable_to_plot=f'average_{metric_to_eval}',
            metric_to_eval=metric_to_eval,
            name_plot=f'average_{metric_to_eval}_training_curve',
            best_epoch=best_epoch,
            experiment_path=experiment_path
        )
        logger.info(f"Average {metric_to_eval} training curve saved.")
        
        # Plot every fold score
        Explainer.plot_curve(
            model=model,
            variable_to_plot=[f'{metric_to_eval}_fold_{x}' for x in range(model.n_fold)],
            metric_to_eval=metric_to_eval,
            name_plot=f'training_{metric_to_eval}_curve_by_fold',
            best_epoch=best_epoch,
            experiment_path=experiment_path
        )
        logger.info(f"Training {metric_to_eval} curve by fold saved.")
        
    @staticmethod
    def evaluate_score(model: BaseModel, metric: str) -> dict:
        progress_df = model.get_iteration_scores()
        
        top_progress_df = (
            progress_df
            .sort(pl.col(f"average_{metric}"), descending=False)
            #select top
            .head(1)
        )
        
        best_epoch = int(top_progress_df['time'][0])
        best_score = top_progress_df[f'average_{metric}'][0]
        best_std = top_progress_df[f'std_{metric}'][0]
        
        best_result = {
            'best_epoch': best_epoch+1,
            'best_score': best_score
        }
        
        if os.environ['PROJECT_STAGE'] == 'stage_1':
            best_score_test = top_progress_df[f'average_{metric}_test'][0]
            best_std_test = top_progress_df[f'std_{metric}_test'][0]
            logger.info(f'Best epoch: {best_epoch}, CV-{metric}: {best_score:.5f} ± {best_std:.5f}, Test-{metric}: {best_score_test:.5f} ± {best_std_test:.5f}')
            
            best_result['best_score_test'] = best_score_test
            
        else:
            logger.info(f'Best epoch: {best_epoch}, CV-{metric}: {best_score:.5f} ± {best_std:.5f}')

        return best_result    
    
    @staticmethod
    def plot_feature_importance(model: BaseModel, feature_dict: FeatureDict, iteration: int) -> None:
        importance_df = model.get_feature_importance(iteration)
        
        # Get top 50 features
        top_50 = importance_df.head(50)
        
        # Create horizontal bar chart with Plotly
        fig = go.Figure(go.Bar(
            x=top_50['average'].to_list(),
            y=top_50['feature'].to_list(),
            orientation='h',
            marker=dict(color='steelblue')
        ))
        
        fig.update_layout(
            title=f"50 TOP feature importance over {model.n_fold} folds average",
            xaxis_title="Average Importance",
            yaxis_title="Feature",
            height=800,
            width=1800,
            yaxis=dict(autorange="reversed")  # Top feature at the top
        )
        
        # Save as PNG
        fig.write_image(
            os.path.join(model.experiment_path, 'models', model.MODEL_NAME, 'explanations', 'importance_plot.png')
        )
        
        # Feature importance Excel
        importance_df.write_excel(
            os.path.join(model.experiment_path, 'models', model.MODEL_NAME, 'explanations', 'feature_importances.xlsx')
        )
