"""VAETKI 112B model implementation."""

from kai.models.vaetki.configuration import VaetkiConfig
from kai.models.vaetki.modeling import (
    VaetkiForCausalLM,
    VaetkiModel,
    VaetkiPreTrainedModel,
)
from kai.registry import ModelRegistry

# Register VAETKI model
ModelRegistry.register(
    model_type="vaetki",
    config_class=VaetkiConfig,
    model_class=VaetkiModel,
    causal_lm_class=VaetkiForCausalLM,
)

__all__ = [
    "VaetkiConfig",
    "VaetkiPreTrainedModel",
    "VaetkiModel",
    "VaetkiForCausalLM",
]
