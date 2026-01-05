"""Solar Open 100B configuration."""

from kai.core.config_base import BaseKoreanLLMConfig


class SolarOpenConfig(BaseKoreanLLMConfig):
    """Configuration for Solar Open 100B model.

    Solar Open 100B is a Mixture of Experts model from Upstage AI with:
    - 102.6B total parameters, 12B active parameters
    - 128 routed experts + 1 shared expert, top-8 selection
    - 48 layers, 64 attention heads, 8 KV heads
    - Standard GQA with optional QK normalization
    """

    model_type = "solar_open"

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.*.gate_proj": "colwise",
        "layers.*.mlp.experts.*.up_proj": "colwise",
        "layers.*.mlp.experts.*.down_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size: int = 196608,
        hidden_size: int = 4096,
        intermediate_size: int = 10240,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        moe_intermediate_size: int = 1280,
        n_routed_experts: int = 128,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 8,
        max_position_embeddings: int = 131072,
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


__all__ = ["SolarOpenConfig"]
