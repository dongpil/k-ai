"""LLLG Hybrid Attention for K-EXAONE.

LLLG = Local-Local-Local-Global pattern:
- 3 layers use sliding window (local) attention
- 1 layer uses full (global) attention
This pattern repeats throughout the model.
"""

from typing import Callable, Optional

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from kai.core.attention import repeat_kv
from kai.core.norm import RMSNorm
from kai.core.rope import apply_rotary_pos_emb


def sliding_window_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    sliding_window: int,
    dropout: float = 0.0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sliding window attention implementation."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    batch_size, num_heads, seq_len, head_dim = query.shape
    kv_seq_len = key_states.shape[2]

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    # Create sliding window mask
    # Each position can only attend to positions within sliding_window distance
    row_indices = torch.arange(seq_len, device=query.device).unsqueeze(1)
    col_indices = torch.arange(kv_seq_len, device=query.device).unsqueeze(0)

    # Positions outside the sliding window get masked
    # Also maintain causal masking (can only attend to past)
    distance = col_indices - row_indices - (kv_seq_len - seq_len)
    sliding_mask = (distance > 0) | (distance < -sliding_window)

    # Apply sliding window mask
    sliding_mask = sliding_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, kv_seq_len]
    attn_weights = attn_weights.masked_fill(sliding_mask, float("-inf"))

    # Apply additional attention mask if provided
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, :kv_seq_len]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def global_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard full attention implementation."""
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class LLLGAttention(nn.Module):
    """LLLG Hybrid Attention module.

    Uses sliding window attention for local layers and full attention for global layers.
    The pattern (e.g., 3 sliding + 1 global) is determined by the config.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        use_qk_norm: bool = True,
        rms_norm_eps: float = 1e-5,
        layer_idx: int | None = None,
        is_sliding: bool = True,
        sliding_window: int = 128,
        attn_implementation: str = "eager",
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = head_dim or hidden_size // num_attention_heads
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = attention_dropout
        self.is_causal = True
        self.is_sliding = is_sliding
        self.sliding_window = sliding_window
        self._attn_implementation = attn_implementation

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * self.head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, hidden_size, bias=False)

        # K-EXAONE always uses QK norm
        self.use_qk_norm = use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape)

        if self.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # Select attention implementation based on layer type
        if self.is_sliding:
            attn_output, attn_weights = sliding_window_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
        else:
            # Check for optimized implementations (SDPA, Flash Attention)
            attention_interface: Callable = global_attention_forward
            if self._attn_implementation != "eager":
                if self._attn_implementation in ALL_ATTENTION_FUNCTIONS:
                    attention_interface = ALL_ATTENTION_FUNCTIONS[self._attn_implementation]

            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


__all__ = ["LLLGAttention", "sliding_window_attention_forward", "global_attention_forward"]
