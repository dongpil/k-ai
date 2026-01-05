"""Solar Open 100B model implementation."""

from kai.models.solar_open.configuration import SolarOpenConfig
from kai.models.solar_open.modeling import (
    SolarOpenForCausalLM,
    SolarOpenModel,
    SolarOpenPreTrainedModel,
)
from kai.registry import ModelRegistry

# Register Solar Open model
ModelRegistry.register(
    model_type="solar_open",
    config_class=SolarOpenConfig,
    model_class=SolarOpenModel,
    causal_lm_class=SolarOpenForCausalLM,
)

__all__ = [
    "SolarOpenConfig",
    "SolarOpenPreTrainedModel",
    "SolarOpenModel",
    "SolarOpenForCausalLM",
]
