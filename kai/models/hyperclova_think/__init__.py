"""HyperCLOVAX SEED Think 32B model."""

from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig
from kai.models.hyperclova_think.modeling import (
    HyperclovaThinkForCausalLM,
    HyperclovaThinkModel,
    HyperclovaThinkPreTrainedModel,
)
from kai.registry import ModelRegistry

# Register model
ModelRegistry.register(
    model_type="hyperclova_think",
    config_class=HyperclovaThinkConfig,
    model_class=HyperclovaThinkModel,
    causal_lm_class=HyperclovaThinkForCausalLM,
)

__all__ = [
    "HyperclovaThinkConfig",
    "HyperclovaThinkForCausalLM",
    "HyperclovaThinkModel",
    "HyperclovaThinkPreTrainedModel",
]
