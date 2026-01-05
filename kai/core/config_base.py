"""Base configuration for K-AI models."""

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation


class BaseKoreanLLMConfig(PretrainedConfig):
    """Base configuration class for Korean LLM models.

    Contains common parameters shared across all K-AI models:
    - Solar-Open-100B (Upstage)
    - K-EXAONE-236B (LG AI Research)
    - A.X-K1 (SKT)
    - VAETKI (NC Soft)
    """

    model_type = "korean_llm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        # Core architecture
        vocab_size: int = 128000,
        hidden_size: int = 4096,
        intermediate_size: int = 10240,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        hidden_act: str = "silu",
        # Position embeddings
        max_position_embeddings: int = 131072,
        rope_theta: float = 1000000.0,
        rope_scaling: dict | None = None,
        partial_rotary_factor: float = 1.0,
        # Normalization
        rms_norm_eps: float = 1e-5,
        # Attention
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        use_qk_norm: bool = False,
        # MoE parameters
        moe_intermediate_size: int = 1280,
        num_experts_per_tok: int = 8,
        n_shared_experts: int = 1,
        n_routed_experts: int = 128,
        routed_scaling_factor: float = 1.0,
        n_group: int = 1,
        topk_group: int = 1,
        first_k_dense_replace: int = 0,
        norm_topk_prob: bool = True,
        # Other
        initializer_range: float = 0.02,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        # Core architecture
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act

        # Position embeddings
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.partial_rotary_factor = partial_rotary_factor

        # Normalization
        self.rms_norm_eps = rms_norm_eps

        # Attention
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.use_qk_norm = use_qk_norm

        # MoE parameters
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob

        # Other
        self.initializer_range = initializer_range
        self.use_cache = use_cache

        # Validate RoPE config
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["BaseKoreanLLMConfig"]
