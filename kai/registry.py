"""Model registry for K-AI models."""

import json
from pathlib import Path


class ModelRegistry:
    """Registry for K-AI model types.

    Handles model type detection and class lookup.
    """

    _registry: dict[str, dict] = {}

    @classmethod
    def register(
        cls,
        model_type: str,
        config_class: type,
        model_class: type,
        causal_lm_class: type,
    ) -> None:
        """Register a model type with its classes."""
        cls._registry[model_type] = {
            "config_class": config_class,
            "model_class": model_class,
            "causal_lm_class": causal_lm_class,
        }

    @classmethod
    def auto_detect_model_type(cls, model_path: str | Path) -> str | None:
        """Detect model type from config.json."""
        config_path = Path(model_path) / "config.json"
        if not config_path.exists():
            return None

        with open(config_path) as f:
            config = json.load(f)

        return config.get("model_type")

    @classmethod
    def get_config_class(cls, model_type: str) -> type | None:
        """Get config class for a model type."""
        if model_type not in cls._registry:
            return None
        return cls._registry[model_type]["config_class"]

    @classmethod
    def get_model_class(cls, model_type: str) -> type | None:
        """Get base model class for a model type."""
        if model_type not in cls._registry:
            return None
        return cls._registry[model_type]["model_class"]

    @classmethod
    def get_causal_lm_class(cls, model_type: str) -> type | None:
        """Get causal LM class for a model type."""
        if model_type not in cls._registry:
            return None
        return cls._registry[model_type]["causal_lm_class"]

    @classmethod
    def list_models(cls) -> list[str]:
        """List all registered model types."""
        return list(cls._registry.keys())

    @classmethod
    def is_registered(cls, model_type: str) -> bool:
        """Check if a model type is registered."""
        return model_type in cls._registry


__all__ = ["ModelRegistry"]
