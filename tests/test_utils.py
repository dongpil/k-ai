"""Tests for utility functions and helpers."""


class TestRotaryEmbedding:
    """Test cases for rotary embeddings."""

    def test_rotate_half(self):
        """Test rotate_half function."""
        import torch

        from kai.core.rope import rotate_half

        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        result = rotate_half(x)

        # rotate_half should swap and negate the first half
        expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
        assert torch.allclose(result, expected)

    def test_apply_rotary_pos_emb(self):
        """Test apply_rotary_pos_emb function."""
        import torch

        from kai.core.rope import apply_rotary_pos_emb

        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 16

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        cos = torch.randn(batch_size, seq_len, head_dim)
        sin = torch.randn(batch_size, seq_len, head_dim)

        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin)

        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape
        assert not torch.isnan(q_embed).any()
        assert not torch.isnan(k_embed).any()


class TestRepeatKV:
    """Test cases for repeat_kv function."""

    def test_repeat_kv_no_repeat(self):
        """Test repeat_kv with n_rep=1 (no repeat)."""
        import torch

        from kai.core.attention import repeat_kv

        hidden_states = torch.randn(2, 4, 8, 16)  # batch, heads, seq, dim
        result = repeat_kv(hidden_states, n_rep=1)

        assert result is hidden_states  # Should return same tensor

    def test_repeat_kv_with_repeat(self):
        """Test repeat_kv with n_rep > 1."""
        import torch

        from kai.core.attention import repeat_kv

        batch = 2
        kv_heads = 2
        seq_len = 8
        head_dim = 16
        n_rep = 4

        hidden_states = torch.randn(batch, kv_heads, seq_len, head_dim)
        result = repeat_kv(hidden_states, n_rep=n_rep)

        expected_shape = (batch, kv_heads * n_rep, seq_len, head_dim)
        assert result.shape == expected_shape


class TestEagerAttention:
    """Test cases for eager attention."""

    def test_eager_attention_forward(self):
        """Test eager_attention_forward function."""
        import torch
        from torch import nn

        from kai.core.attention import eager_attention_forward

        # Create a mock module with required attributes
        class MockModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_key_value_groups = 2
                self.training = False

        module = MockModule()

        batch = 2
        num_heads = 8
        seq_len = 16
        head_dim = 32

        query = torch.randn(batch, num_heads, seq_len, head_dim)
        key = torch.randn(batch, num_heads // 2, seq_len, head_dim)
        value = torch.randn(batch, num_heads // 2, seq_len, head_dim)
        scaling = head_dim**-0.5

        attn_output, attn_weights = eager_attention_forward(
            module=module,
            query=query,
            key=key,
            value=value,
            attention_mask=None,
            scaling=scaling,
        )

        # Output shape is (batch, seq_len, num_heads, head_dim) before reshape in attention layer
        assert attn_output.shape == (batch, seq_len, num_heads, head_dim)
        assert attn_weights.shape == (batch, num_heads, seq_len, seq_len)
