"""HyperCLOVAX SEED Omni 8B model."""

from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig
from kai.models.hyperclova_omni.modeling import (
    HyperclovaOmniForCausalLM,
    HyperclovaOmniModel,
    HyperclovaOmniPreTrainedModel,
)
from kai.registry import ModelRegistry

# Register model
ModelRegistry.register(
    model_type="hyperclova_omni",
    config_class=HyperclovaOmniConfig,
    model_class=HyperclovaOmniModel,
    causal_lm_class=HyperclovaOmniForCausalLM,
)

__all__ = [
    "HyperclovaOmniConfig",
    "HyperclovaOmniForCausalLM",
    "HyperclovaOmniModel",
    "HyperclovaOmniPreTrainedModel",
]
