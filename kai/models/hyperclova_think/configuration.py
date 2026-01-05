"""HyperCLOVAX SEED Think 32B configuration."""

from kai.core.config_base import BaseKoreanLLMConfig


class HyperclovaThinkConfig(BaseKoreanLLMConfig):
    """Configuration for HyperCLOVAX SEED Think 32B model.

    HyperCLOVAX SEED Think 32B is a dense vision-language model from Naver with:
    - 32B parameters (dense, no MoE)
    - 72 layers, 40 attention heads, 8 KV heads
    - 5120 hidden size, 24192 intermediate size
    - 128K context length
    - Optional "thinking mode" for deep reasoning with <think>...</think> tags
    - Korean-centric reasoning and agentic capabilities
    """

    model_type = "hyperclova_think"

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
        vocab_size: int = 128256,
        hidden_size: int = 5120,
        intermediate_size: int = 24192,
        num_hidden_layers: int = 72,
        num_attention_heads: int = 40,
        num_key_value_heads: int = 8,
        head_dim: int | None = None,
        max_position_embeddings: int = 131072,
        rope_theta: float = 50000000.0,
        rms_norm_eps: float = 1e-5,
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

        # Calculate head_dim if not provided
        if head_dim is None:
            head_dim = hidden_size // num_attention_heads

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


__all__ = ["HyperclovaThinkConfig"]
