"""VAETKI 112B configuration."""

from kai.core.config_base import BaseKoreanLLMConfig


class VaetkiConfig(BaseKoreanLLMConfig):
    """Configuration for VAETKI 112B model.

    VAETKI is an industry-specialized model from NC AI with:
    - 112.2B total parameters, 10.1B active parameters
    - 128 experts, top-8 selection (No shared expert mentioned)
    - Optimized for on-premise and edge servers
    - Multimodal capabilities (Vision integration)
    """

    model_type = "vaetki"

    def __init__(
        self,
        vocab_size: int = 128000,  # Estimated
        hidden_size: int = 4096,
        intermediate_size: int = 10240,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        moe_intermediate_size: int = 1280,
        n_routed_experts: int = 128,
        n_shared_experts: int = 0,  # No shared expert mentioned in doc
        num_experts_per_tok: int = 8,
        max_position_embeddings: int = 128000,
        rope_theta: float = 1000000.0,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            moe_intermediate_size=moe_intermediate_size,
            n_routed_experts=n_routed_experts,
            n_shared_experts=n_shared_experts,
            num_experts_per_tok=num_experts_per_tok,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            **kwargs,
        )


__all__ = ["VaetkiConfig"]
