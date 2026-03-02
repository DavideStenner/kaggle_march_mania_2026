import logging

from typing import Dict, Type

logger = logging.getLogger(__name__)

class GoldTransformationSelector:
    """Selector for choosing gold transformation strategies"""
    
    _strategies: Dict[str, Type] = {}
    
    @classmethod
    def register(cls, name: str, strategy_class: Type) -> None:
        """Register a transformation strategy"""
        logger.info(f"Registering gold transformation strategy: {name}")
        cls._strategies[name] = strategy_class
    
    @classmethod
    def get(cls, name: str):
        """Get a transformation strategy instance"""
        if name not in cls._strategies:
            available = ', '.join(cls._strategies.keys())
            raise ValueError(
                f"Unknown transformation strategy: '{name}'. "
                f"Available strategies: {available}"
            )
        
        logger.info(f"Selected transformation strategy: {name}")
        return cls._strategies[name]()
    
    @classmethod
    def list_strategies(cls) -> list[str]:
        """List all available transformation strategies"""
        return list(cls._strategies.keys())