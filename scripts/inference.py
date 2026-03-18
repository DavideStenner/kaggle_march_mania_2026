import logging
import os
import json

import numpy as np
import polars as pl
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression

from ncc.utils.logger import setup_logger
from ncc.trainer.model_factory import ModelFactory

load_dotenv()

logger = logging.getLogger(__name__)


def _brier_score(preds: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((preds - labels) ** 2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run inference / OOF CV for March Madness ensemble")
    parser.add_argument("-e", "--experiment", type=str, required=True, help="Experiment name")
    parser.add_argument(
        "-m", "--models",
        type=str,
        required=True,
        help="Model names to load and ensemble (e.g. lightgbm xgboost)"
    )
    args = parser.parse_args()

    setup_logger(experiment=args.experiment, filename="inference.log")

    experiment_path: str = os.path.join("experiments", args.experiment)
    gold_path: str = os.path.join(experiment_path, os.environ["GOLD_FOLDER"], "gold_dataset.parquet")
    feature_info_path: str = os.path.join(experiment_path, os.environ["GOLD_FOLDER"], "feature_dict.json")

    with open(feature_info_path, "r") as f:
        feature_dict = json.load(f)

    n_fold = int(os.getenv("NUM_FOLD", "5"))
    target_col: str = feature_dict["target_list"][0]
    index_cols: list[str] = feature_dict["index_col_list"]

    if os.environ["PROJECT_STAGE"] == "stage_1":
        gold_data = pl.read_parquet(gold_path)
        train_data = gold_data.filter(pl.col("train_stage") == "train").with_row_index("__row_idx__")
        test_data = gold_data.filter(pl.col("train_stage") == "test")
        match_is_tournament = train_data.select(pl.col('DayNumFeat') >= 134).to_numpy().reshape(-1)

        train_labels = train_data.select(target_col).to_numpy().reshape(-1)
        test_labels = test_data.select(target_col).to_numpy().reshape(-1)

        oof_preds_per_model: dict[str, np.ndarray] = {}
        test_preds_per_model: dict[str, np.ndarray] = {}
        test_preds_all_per_model: dict[str, np.ndarray] = {}
        sub_preds_all_per_model: dict[str, np.ndarray] = {}

        submission_path: str = os.path.join(experiment_path, os.environ["GOLD_FOLDER"], "SampleSubmissionStage2.parquet")
        submission_data = pl.read_parquet(submission_path)
        logger.info(f"Loaded submission data: {submission_data.shape[0]} rows")

        model_list = [model.strip() for model in args.models.split(",")]
        logger.info(f"Models to load and ensemble: {model_list}")
        
        for model_name in model_list:
            model_name = model_name.strip()
            
            logger.info(f"Loading model: {model_name}")
            TrainedModel = ModelFactory.load_model(name=model_name, experiment_path=experiment_path)

            # load best iteration for this model
            with open(
                os.path.join(
                    experiment_path, "models", TrainedModel.MODEL_NAME, "best_result.json"
                ), "r"
            ) as f:
                best_iteration = json.load(f)["best_epoch"]

            logger.info(f"{model_name} - Loaded best iteration: {best_iteration}")
                
            oof_preds = np.full(len(train_data), np.nan)
            
            for fold_ in range(n_fold):
                fold_data = train_data.with_columns(
                    pl.col("fold_info").str.split(", ").list.get(fold_).alias("current_fold")
                )
                valid_data = fold_data.filter(pl.col("current_fold") == "v")
                valid_indices = valid_data["__row_idx__"].to_numpy()

                preds = TrainedModel.predict(
                    valid_data, model=TrainedModel.model_list[fold_], 
                    num_iteration=best_iteration
                )
                oof_preds[valid_indices] = preds

            if np.isnan(oof_preds).any():
                n_missing = int(np.isnan(oof_preds).sum())
                logger.info(f"{model_name}: {n_missing} OOF rows have no prediction.")

            oof_score = _brier_score(oof_preds[~np.isnan(oof_preds) & match_is_tournament], train_labels[~np.isnan(oof_preds) & match_is_tournament])
            logger.info(f"{model_name} OOF Brier Score: {oof_score:.6f}")
            
            # Save OOF predictions for this model
            oof_preds_per_model[model_name] = oof_preds

            # Test predictions: average over all fold models            
            fold_test_preds = np.stack(
                [
                    TrainedModel.predict(
                        test_data, TrainedModel.model_list[fold_], 
                        num_iteration=best_iteration
                    )
                    for fold_ in range(n_fold)
                ]
            )
            test_preds = fold_test_preds.mean(axis=0)
            test_score = _brier_score(test_preds, test_labels)
            logger.info(f"{model_name} Test Brier Score (kfold avg): {test_score:.6f}")
            test_preds_per_model[model_name] = test_preds

            # model_all predictions
            test_all_preds = TrainedModel.predict(
                test_data, TrainedModel.model_all, num_iteration=best_iteration
            )
            test_all_score = _brier_score(test_all_preds, test_labels)
            logger.info(f"{model_name} Test Brier Score (model_all): {test_all_score:.6f}")
            test_preds_all_per_model[model_name] = test_all_preds

            # Submission predictions (model_all)
            sub_preds_all_per_model[model_name] = TrainedModel.predict(
                submission_data, TrainedModel.model_all, num_iteration=best_iteration
            )
            logger.info(f"{model_name} Submission predictions generated ({len(submission_data)} rows)")

        # --- Ensemble ---
        stacked_oof = np.stack(list(oof_preds_per_model.values()))  # (n_models, n_train)
        ensemble_oof = np.nanmean(stacked_oof, axis=0)
        
        if np.isnan(ensemble_oof).any():
            n_missing = int(np.isnan(ensemble_oof).sum())
            logger.info(f"Ensemble OOF has {n_missing} rows with NaN predictions.")

        ensemble_oof_score = _brier_score(
            ensemble_oof[~np.isnan(ensemble_oof) & match_is_tournament], train_labels[~np.isnan(ensemble_oof) & match_is_tournament]
        )
        logger.info(f"\nEnsemble OOF Brier Score ({', '.join(model_list)}): {ensemble_oof_score:.6f}")

        stacked_test = np.stack(list(test_preds_per_model.values()))
        ensemble_test = stacked_test.mean(axis=0)
        ensemble_test_score = _brier_score(ensemble_test, test_labels)
        logger.info(f"Ensemble Test Brier Score ({', '.join(model_list)}): {ensemble_test_score:.6f}")

        stacked_test_all = np.stack(list(test_preds_all_per_model.values()))
        ensemble_test_all = stacked_test_all.mean(axis=0)
        ensemble_test_all_score = _brier_score(ensemble_test_all, test_labels)
        logger.info(f"Ensemble Test Brier Score model_all ({', '.join(model_list)}): {ensemble_test_all_score:.6f}")

        # --- Stacked LR meta-model ---
        meta_oof = np.column_stack([oof_preds_per_model[m] for m in model_list])  # (n_train, n_models)
        valid_lr_rows = ~np.isnan(meta_oof).any(axis=1)
        lr_meta = LogisticRegression(max_iter=1000)
        lr_meta.fit(meta_oof[valid_lr_rows], train_labels[valid_lr_rows])
        
        logger.info(f"Trained Logistic Regression: {lr_meta.coef_}")
        
        oof_lr_preds = np.full(len(train_data), np.nan)
        oof_lr_preds[valid_lr_rows] = lr_meta.predict_proba(meta_oof[valid_lr_rows])[:, 1]
        oof_lr_score = _brier_score(oof_lr_preds[valid_lr_rows & match_is_tournament], train_labels[valid_lr_rows & match_is_tournament])
        logger.info(f"Stacked LR OOF Brier Score: {oof_lr_score:.6f}")

        X_meta_test = np.column_stack([test_preds_all_per_model[m] for m in model_list])
        test_lr_preds = lr_meta.predict_proba(X_meta_test)[:, 1]
        test_lr_score = _brier_score(test_lr_preds, test_labels)
        logger.info(f"Stacked LR Test Brier Score (model_all inputs): {test_lr_score:.6f}")

        # --- Save OOF predictions ---
        oof_df = train_data.select(index_cols + [target_col]).with_columns(
            pl.Series("oof_pred_ensemble", ensemble_oof),
            pl.Series("oof_pred_stacked_lr", oof_lr_preds),
            *[
                pl.Series(f"oof_pred_{model_name}", oof_preds_per_model[model_name])
                for model_name in model_list
            ]
        )
        oof_output_path = os.path.join(experiment_path, "data", "inference", "inference_oof.parquet")
        oof_df.write_parquet(oof_output_path)
        logger.info(f"OOF predictions saved to {oof_output_path}")

        # --- Save test predictions ---
        test_df = test_data.select(index_cols + [target_col]).with_columns(
            pl.Series("pred_ensemble", ensemble_test),
            pl.Series("pred_ensemble_model_all", ensemble_test_all),
            pl.Series("pred_stacked_lr", test_lr_preds),
            *[
                pl.Series(f"pred_{model_name}", test_preds_per_model[model_name])
                for model_name in model_list
            ],
            *[
                pl.Series(f"pred_{model_name}_model_all", test_preds_all_per_model[model_name])
                for model_name in model_list
            ]
        )
        test_output_path = os.path.join(experiment_path, "data", "inference", "inference_test.parquet")
        test_df.write_parquet(test_output_path)
        logger.info(f"Test predictions saved to {test_output_path}")

        # --- Save scores summary ---
        scores: dict = {
            "ensemble_oof_brier": ensemble_oof_score,
            "ensemble_test_brier": ensemble_test_score,
            "ensemble_test_brier_model_all": ensemble_test_all_score,
            "stacked_lr_oof_brier": oof_lr_score,
            "stacked_lr_test_brier": test_lr_score,
        }
        for model_name in model_list:
            oof_m = oof_preds_per_model[model_name]
            test_m = test_preds_per_model[model_name]
            test_m_all = test_preds_all_per_model[model_name]
            valid_m = ~np.isnan(oof_m)
            
            if np.isnan(oof_m).any():
                n_missing = int(np.isnan(oof_m).sum())
                logger.info(f"{model_name} OOF has {n_missing} rows with NaN predictions. These will be ignored in the OOF score calculation.")
            
            scores[f"{model_name}_oof_brier"] = _brier_score(oof_m[valid_m & match_is_tournament], train_labels[valid_m & match_is_tournament])
            scores[f"{model_name}_test_brier"] = _brier_score(test_m, test_labels)
            scores[f"{model_name}_test_brier_model_all"] = _brier_score(test_m_all, test_labels)

        scores_path = os.path.join(experiment_path, "data", "inference", "inference_scores.json")
        with open(scores_path, "w") as f:
            json.dump(scores, f, indent=4)
        logger.info(f"Scores saved to {scores_path}")

        # --- Save submission ---
        X_meta_sub = np.column_stack([sub_preds_all_per_model[m] for m in model_list])
        sub_lr_preds = lr_meta.predict_proba(X_meta_sub)[:, 1]
        submission_df = submission_data.select(["ID"]).with_columns(
            pl.Series("Pred", sub_lr_preds)
        )
        submission_output_path = os.path.join(experiment_path, "data", "inference", "stacked_submission.csv")
        submission_df.sort('ID').write_csv(submission_output_path)
        logger.info(f"Submission saved to {submission_output_path} ({len(submission_df)} rows)")

    elif os.environ["PROJECT_STAGE"] == "stage_2":
        gold_data = pl.read_parquet(gold_path)
        train_data = gold_data.filter(pl.col("train_stage") == "train").with_row_index("__row_idx__")
        match_is_tournament = train_data.select(pl.col('DayNumFeat') >= 134).to_numpy().reshape(-1)
        
        train_labels = train_data.select(target_col).to_numpy().reshape(-1)

        oof_preds_per_model: dict[str, np.ndarray] = {}
        sub_preds_blend_per_model: dict[str, np.ndarray] = {}
        sub_preds_all_per_model: dict[str, np.ndarray] = {}

        submission_path: str = os.path.join(experiment_path, os.environ["GOLD_FOLDER"], "SampleSubmissionStage2.parquet")
        submission_data = pl.read_parquet(submission_path)
        logger.info(f"Loaded submission data: {submission_data.shape[0]} rows")

        model_list = [model.strip() for model in args.models.split(",")]
        logger.info(f"Models to load and ensemble: {model_list}")

        for model_name in model_list:
            model_name = model_name.strip()

            logger.info(f"Loading model: {model_name}")
            TrainedModel = ModelFactory.load_model(name=model_name, experiment_path=experiment_path)

            with open(
                os.path.join(
                    experiment_path, "models", TrainedModel.MODEL_NAME, "best_result.json"
                ), "r"
            ) as f:
                best_iteration = json.load(f)["best_epoch"]

            logger.info(f"{model_name} - Loaded best iteration: {best_iteration}")

            # OOF predictions from fold models (used to train LR meta-model)
            oof_preds = np.full(len(train_data), np.nan)

            for fold_ in range(n_fold):
                fold_data = train_data.with_columns(
                    pl.col("fold_info").str.split(", ").list.get(fold_).alias("current_fold")
                )
                valid_data = fold_data.filter(pl.col("current_fold") == "v").filter(pl.col('DayNumFeat') >= 134)
                valid_indices = valid_data["__row_idx__"].to_numpy()

                preds = TrainedModel.predict(
                    valid_data, model=TrainedModel.model_list[fold_],
                    num_iteration=best_iteration
                )
                oof_preds[valid_indices] = preds

            if np.isnan(oof_preds).any():
                n_missing = int(np.isnan(oof_preds).sum())
                logger.info(f"{model_name}: {n_missing} OOF rows have no prediction.")

            oof_score = _brier_score(oof_preds[~np.isnan(oof_preds) & match_is_tournament], train_labels[~np.isnan(oof_preds) & match_is_tournament])
            logger.info(f"{model_name} OOF Brier Score: {oof_score:.6f}")
            oof_preds_per_model[model_name] = oof_preds

            # Blend: average of fold models on submission
            fold_sub_preds = np.stack(
                [
                    TrainedModel.predict(
                        submission_data, TrainedModel.model_list[fold_],
                        num_iteration=best_iteration
                    )
                    for fold_ in range(n_fold)
                ]
            )
            sub_preds_blend_per_model[model_name] = fold_sub_preds.mean(axis=0)

            # model_all predictions on submission
            sub_preds_all_per_model[model_name] = TrainedModel.predict(
                submission_data, TrainedModel.model_all, num_iteration=best_iteration
            )
            logger.info(f"{model_name} Submission predictions generated ({len(submission_data)} rows)")

        # --- Blend ensemble (average fold models across all model types) ---
        stacked_sub_blend = np.stack(list(sub_preds_blend_per_model.values()))
        ensemble_sub_blend = stacked_sub_blend.mean(axis=0)

        # --- model_all ensemble (average model_all across all model types) ---
        stacked_sub_all = np.stack(list(sub_preds_all_per_model.values()))
        ensemble_sub_all = stacked_sub_all.mean(axis=0)

        # --- Blend model (average model_all across all model types) ---

        # --- Blend model (average all fold models across all model types) ---
        meta_oof = np.column_stack([oof_preds_per_model[m] for m in model_list])
        oof_blend_preds = np.nanmean(meta_oof, axis=1)
        valid_lr_rows = ~np.isnan(meta_oof).any(axis=1)
        oof_blend_score = _brier_score(oof_blend_preds[valid_lr_rows & match_is_tournament], train_labels[valid_lr_rows & match_is_tournament])
        logger.info(f"Blend OOF Brier Score: {oof_blend_score:.6f}")
        

        # --- Stacked LR meta-model (trained on OOF, applied to model_all preds) ---
        meta_oof = np.column_stack([oof_preds_per_model[m] for m in model_list])
        valid_lr_rows = ~np.isnan(meta_oof).any(axis=1)
        lr_meta = LogisticRegression(max_iter=1000)
        lr_meta.fit(meta_oof[valid_lr_rows], train_labels[valid_lr_rows])
        logger.info(f"Trained Logistic Regression: {lr_meta.coef_}")

        oof_lr_preds = np.full(len(train_data), np.nan)
        oof_lr_preds[valid_lr_rows] = lr_meta.predict_proba(meta_oof[valid_lr_rows])[:, 1]
        oof_lr_score = _brier_score(oof_lr_preds[valid_lr_rows & match_is_tournament], train_labels[valid_lr_rows & match_is_tournament])
        logger.info(f"Stacked LR OOF Brier Score: {oof_lr_score:.6f}")

        X_meta_sub = np.column_stack([sub_preds_all_per_model[m] for m in model_list])
        sub_lr_preds = lr_meta.predict_proba(X_meta_sub)[:, 1]

        # --- Save OOF predictions ---
        oof_df = train_data.select(index_cols + [target_col]).with_columns(
            pl.Series("oof_pred_stacked_lr", oof_lr_preds),
            *[
                pl.Series(f"oof_pred_{model_name}", oof_preds_per_model[model_name])
                for model_name in model_list
            ]
        )
        oof_output_path = os.path.join(experiment_path, "data", "inference", "inference_oof.parquet")
        oof_df.write_parquet(oof_output_path)
        logger.info(f"OOF predictions saved to {oof_output_path}")

        # --- Save scores summary ---
        scores: dict = {
            "stacked_lr_oof_brier": oof_lr_score,
        }
        for model_name in model_list:
            oof_m = oof_preds_per_model[model_name]
            valid_m = ~np.isnan(oof_m)
            scores[f"{model_name}_oof_brier"] = _brier_score(oof_m[valid_m & match_is_tournament], train_labels[valid_m & match_is_tournament])

        scores_path = os.path.join(experiment_path, "data", "inference", "inference_scores.json")
        with open(scores_path, "w") as f:
            json.dump(scores, f, indent=4)
        logger.info(f"Scores saved to {scores_path}")

        # --- Save blend submission ---
        blend_submission_df = submission_data.select(["ID"]).with_columns(
            pl.Series("Pred", ensemble_sub_blend)
        )
        blend_output_path = os.path.join(experiment_path, "data", "inference", "blend_submission.csv")
        blend_submission_df.sort("ID").write_csv(blend_output_path)
        logger.info(f"Blend submission saved to {blend_output_path} ({len(blend_submission_df)} rows)")

        # --- Save model_all submission ---
        model_all_submission_df = submission_data.select(["ID"]).with_columns(
            pl.Series("Pred", ensemble_sub_all)
        )
        model_all_output_path = os.path.join(experiment_path, "data", "inference", "model_all_submission.csv")
        model_all_submission_df.sort("ID").write_csv(model_all_output_path)
        logger.info(f"Model_all submission saved to {model_all_output_path} ({len(model_all_submission_df)} rows)")

        # --- Save stacked LR submission ---
        stacked_submission_df = submission_data.select(["ID"]).with_columns(
            pl.Series("Pred", sub_lr_preds)
        )
        stacked_output_path = os.path.join(experiment_path, "data", "inference", "stacked_submission.csv")
        stacked_submission_df.sort("ID").write_csv(stacked_output_path)
        logger.info(f"Stacked LR submission saved to {stacked_output_path} ({len(stacked_submission_df)} rows)")

    else:
        raise ValueError(f"Invalid PROJECT_STAGE: {os.environ['PROJECT_STAGE']}")
