from ...trainer.models.catboost_model import CatBoostModel
from ...trainer.models.xgboost_model import XgboostModel
from ...trainer.models.logistic_model import LogisticRegressionModel

from ...etl.gold.transformations.base import FeatureDict
from .base_model import BaseModel
from .lightgbm_model import LightGBMModel
from ...etl.silver.calculations import NEW_MATCH_STATS_COLUMNS

# (registry_name, base_model_class, features_to_drop)
FEATURE_FAMILIES: list[tuple[str, type[BaseModel], list[str]]] = []

for model_name, ModelClass in [
    ('lightgbm', LightGBMModel),
    ('xgboost', XgboostModel),
    ('catboost', CatBoostModel),
    ('logistic', LogisticRegressionModel)
]:
    FEATURE_FAMILIES.extend([
        (f'noseed_{model_name}', ModelClass, ['seed']),
        (f'norank_{model_name}', ModelClass, ['seed', 'elo']),
        (f'nostats_{model_name}', ModelClass, ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF", "Score"]),
        (f'noeff_{model_name}', ModelClass, NEW_MATCH_STATS_COLUMNS),
        (f'nodiff_{model_name}', ModelClass, ['diff'])
    ])

# dictionary which map registry name to the original registry name 'noseed_lightgbm' -> lightgbm, 'norank_catboost' -> catboost which is the base registry name
UDF_BASE_MODEL = {
    registry_name: registry_name.split('_', 1)[1]  # Extract base model name after the first underscore
    for registry_name, _, _ in FEATURE_FAMILIES
}
def _make_filtered_model(registry_name: str, base_model: type[BaseModel], drop_feature: list[str]) -> type:
    """Dynamically create a base_model subclass that drops features
    whose names contain any of the given tokens (case-insensitive)."""
    class_name = ''.join(part.capitalize() for part in registry_name.split('_')) + 'Model'
    drop_feature = [t.lower() for t in drop_feature]

    def _filter(feature_list: list[str]) -> list[str]:
        return [f for f in feature_list if not any(t.lower() in f.lower() for t in drop_feature)]

    def train(self, gold_path: str, feature_dict: FeatureDict) -> None:
        feature_dict['feature_list'] = _filter(feature_dict['feature_list'])
        feature_dict['numerical_list'] = [col for col in feature_dict['numerical_list'] if col in feature_dict['feature_list']]
        feature_dict['categorical_list'] = [col for col in feature_dict['categorical_list'] if col in feature_dict['feature_list']]

        super(type(self), self).train(gold_path, feature_dict)  # type: ignore[misc]

    def train_full(self, gold_path: str, feature_dict: FeatureDict) -> None:
        feature_dict['feature_list'] = _filter(feature_dict['feature_list'])
        feature_dict['numerical_list'] = [col for col in feature_dict['numerical_list'] if col in feature_dict['feature_list']]
        feature_dict['categorical_list'] = [col for col in feature_dict['categorical_list'] if col in feature_dict['feature_list']]

        super(type(self), self).train_full(gold_path, feature_dict)  # type: ignore[misc]

    return type(
        class_name,
        (base_model,),
        {
            'MODEL_NAME': class_name,
            'train': train,
            'train_full': train_full,
            '__module__': __name__,
            '__qualname__': class_name,
        },
    )


# Dynamically generated model classes, keyed by registry name
UDF_MODELS: dict[str, type] = {
    registry_name: _make_filtered_model(
        registry_name=registry_name, base_model=base_model, drop_feature=drop_feature
    )
    for registry_name, base_model, drop_feature in FEATURE_FAMILIES
}

# Inject into module globals so pickle can resolve classes by module.ClassName
for _cls in UDF_MODELS.values():
    globals()[_cls.__name__] = _cls