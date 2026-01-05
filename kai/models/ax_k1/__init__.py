"""A.X-K1 519B model implementation."""

from kai.models.ax_k1.configuration import AXK1Config
from kai.models.ax_k1.modeling import (
    AXK1ForCausalLM,
    AXK1Model,
    AXK1PreTrainedModel,
)
from kai.registry import ModelRegistry

# Register A.X-K1 model
ModelRegistry.register(
    model_type="ax_k1",
    config_class=AXK1Config,
    model_class=AXK1Model,
    causal_lm_class=AXK1ForCausalLM,
)

__all__ = [
    "AXK1Config",
    "AXK1PreTrainedModel",
    "AXK1Model",
    "AXK1ForCausalLM",
]
