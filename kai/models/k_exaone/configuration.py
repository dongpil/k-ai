"""K-EXAONE 236B configuration."""

from kai.core.config_base import BaseKoreanLLMConfig


class KExaoneConfig(BaseKoreanLLMConfig):
    """Configuration for K-EXAONE 236B model.

    K-EXAONE 236B is a Mixture of Experts model from LG AI Research with:
    - 236B total parameters, 23B active parameters
    - 128 routed experts + 1 shared expert, top-8 selection
    - 48 layers, 64 attention heads, 8 KV heads
    - LLLG Hybrid Attention (3 sliding window + 1 global pattern)
    - Sliding window size of 128 tokens
    - QK normalization enabled
    """

    model_type = "k_exaone"

    def __init__(
        self,
        vocab_size: int = 153600,
        hidden_size: int = 4096,
        intermediate_size: int = 10240,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        moe_intermediate_size: int = 1280,
        n_routed_experts: int = 128,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 8,
        max_position_embeddings: int = 262144,  # 256K context
        rope_theta: float = 1000000.0,
        # LLLG specific parameters
        sliding_window: int = 128,
        lllg_pattern: tuple[int, ...] = (3, 1),  # 3 sliding, 1 global
        use_qk_norm: bool = True,
        **kwargs,
    ):
        # LLLG-specific attributes
        self.sliding_window = sliding_window
        self.lllg_pattern = lllg_pattern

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
            use_qk_norm=use_qk_norm,
            **kwargs,
        )

    def is_sliding_layer(self, layer_idx: int) -> bool:
        """Check if a layer uses sliding window attention.

        LLLG pattern: 3 sliding layers followed by 1 global layer.
        """
        sliding_count, global_count = self.lllg_pattern
        pattern_length = sliding_count + global_count
        position_in_pattern = layer_idx % pattern_length
        return position_in_pattern < sliding_count


__all__ = ["KExaoneConfig"]
