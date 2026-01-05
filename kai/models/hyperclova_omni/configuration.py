"""HyperCLOVAX SEED Omni 8B configuration."""

from kai.core.config_base import BaseKoreanLLMConfig


class HyperclovaOmniConfig(BaseKoreanLLMConfig):
    """Configuration for HyperCLOVAX SEED Omni 8B model.

    HyperCLOVAX SEED Omni 8B is a dense Llama-based model from Naver with:
    - 8B parameters (dense, no MoE)
    - 36 layers, 32 attention heads, 8 KV heads
    - 4096 hidden size, 12288 intermediate size
    - Multimodal capabilities (text, vision, audio)
    - Based on Llama architecture with GQA
    """

    model_type = "hyperclova_omni"

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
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
        vocab_size: int = 200704,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 8192,
        rope_theta: float = 5000000.0,
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "silu",
        attention_bias: bool = False,
        mlp_bias: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        # Disable MoE - this is a dense model
        kwargs.setdefault("n_routed_experts", 0)
        kwargs.setdefault("n_shared_experts", 0)
        kwargs.setdefault("num_experts_per_tok", 0)
        kwargs.setdefault("first_k_dense_replace", num_hidden_layers)

        self.head_dim = head_dim
        self.mlp_bias = mlp_bias

        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            hidden_act=hidden_act,
            attention_bias=attention_bias,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["HyperclovaOmniConfig"]
