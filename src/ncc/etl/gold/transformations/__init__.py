from .default import DefaultTransformation
from ..selector import GoldTransformationSelector

# Register all transformation strategies
GoldTransformationSelector.register("default", DefaultTransformation)