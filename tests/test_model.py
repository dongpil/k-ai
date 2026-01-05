"""Tests for SolarOpen model components."""

import pytest
import torch

from kai.models.solar_open.configuration import SolarOpenConfig


def get_mini_config():
    """Get a minimal config for testing."""
    return SolarOpenConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )


class TestRMSNorm:
    """Test cases for RMSNorm."""

    def test_rms_norm_forward(self):
        """Test RMSNorm forward pass."""
        from kai.core.norm import RMSNorm

        hidden_size = 64
        batch_size = 2
        seq_len = 8

        norm = RMSNorm(hidden_size)
        x = torch.randn(batch_size, seq_len, hidden_size)

        output = norm(x)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    def test_rms_norm_output_normalized(self):
        """Test that RMSNorm output has approximately unit variance."""
        from kai.core.norm import RMSNorm

        hidden_size = 256
        norm = RMSNorm(hidden_size)
        x = torch.randn(4, 16, hidden_size) * 10  # Large values

        output = norm(x)

        # Check that variance is reduced
        assert output.var().item() < x.var().item()


class TestSolarOpenMLP:
    """Test cases for SolarOpenMLP."""

    def test_mlp_forward(self):
        """Test MLP forward pass."""
        from kai.models.solar_open.modeling import SolarOpenMLP

        config = get_mini_config()
        mlp = SolarOpenMLP(config)

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)

        output = mlp(x)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    def test_mlp_custom_sizes(self):
        """Test MLP with custom hidden and intermediate sizes."""
        from kai.models.solar_open.modeling import SolarOpenMLP

        config = get_mini_config()
        custom_hidden = 32
        custom_intermediate = 64

        mlp = SolarOpenMLP(config, hidden_size=custom_hidden, intermediate_size=custom_intermediate)

        x = torch.randn(2, 4, custom_hidden)
        output = mlp(x)

        assert output.shape == x.shape


class TestSigmoidTopKRouter:
    """Test cases for SigmoidTopKRouter."""

    def test_router_forward(self):
        """Test router forward pass."""
        from kai.core.moe import SigmoidTopKRouter

        config = get_mini_config()
        router = SigmoidTopKRouter(
            hidden_size=config.hidden_size,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
        )

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)

        topk_indices, topk_weights = router(x)

        # Check shapes
        assert topk_indices.shape == (batch_size * seq_len, config.num_experts_per_tok)
        assert topk_weights.shape == (batch_size * seq_len, config.num_experts_per_tok)

        # Check indices are valid
        assert (topk_indices >= 0).all()
        assert (topk_indices < config.n_routed_experts).all()

        # Check weights are positive
        assert (topk_weights >= 0).all()


class TestSolarOpenMoE:
    """Test cases for SolarOpenMoE."""

    def test_moe_forward(self):
        """Test MoE forward pass."""
        from kai.models.solar_open.modeling import SolarOpenMoE

        config = get_mini_config()
        moe = SolarOpenMoE(config)

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)

        output = moe(x)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestSolarOpenAttention:
    """Test cases for SolarOpenAttention."""

    def test_attention_forward(self):
        """Test attention forward pass."""
        from kai.core.rope import BaseRotaryEmbedding
        from kai.models.solar_open.modeling import SolarOpenAttention

        config = get_mini_config()
        attention = SolarOpenAttention(config, layer_idx=0)
        rotary_emb = BaseRotaryEmbedding(config)

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = rotary_emb(x, position_ids)

        output, attn_weights = attention(
            hidden_states=x,
            position_embeddings=position_embeddings,
            attention_mask=None,
        )

        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestSolarOpenDecoderLayer:
    """Test cases for SolarOpenDecoderLayer."""

    def test_decoder_layer_forward(self):
        """Test decoder layer forward pass."""
        from kai.core.rope import BaseRotaryEmbedding
        from kai.models.solar_open.modeling import SolarOpenDecoderLayer

        config = get_mini_config()
        layer = SolarOpenDecoderLayer(config, layer_idx=0)
        rotary_emb = BaseRotaryEmbedding(config)

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = rotary_emb(x, position_ids)

        output = layer(
            hidden_states=x,
            position_embeddings=position_embeddings,
        )

        assert output.shape == x.shape
        assert not torch.isnan(output).any()


@pytest.mark.slow
class TestSolarOpenModel:
    """Test cases for full SolarOpen model."""

    def test_model_forward(self):
        """Test model forward pass."""
        from kai.models.solar_open.modeling import SolarOpenModel

        config = get_mini_config()
        model = SolarOpenModel(config)
        model.eval()

        batch_size = 2
        seq_len = 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert not torch.isnan(outputs.last_hidden_state).any()


@pytest.mark.slow
class TestSolarOpenForCausalLM:
    """Test cases for SolarOpenForCausalLM."""

    def test_causal_lm_forward(self):
        """Test causal LM forward pass."""
        from kai.models.solar_open.modeling import SolarOpenForCausalLM

        config = get_mini_config()
        model = SolarOpenForCausalLM(config)
        model.eval()

        batch_size = 2
        seq_len = 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
        assert not torch.isnan(outputs.logits).any()

    def test_causal_lm_with_labels(self):
        """Test causal LM with labels (loss computation)."""
        from kai.models.solar_open.modeling import SolarOpenForCausalLM

        config = get_mini_config()
        model = SolarOpenForCausalLM(config)
        model.eval()

        batch_size = 2
        seq_len = 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=labels)

        assert outputs.loss is not None
        assert outputs.loss.dim() == 0  # Scalar
        assert not torch.isnan(outputs.loss)

    def test_causal_lm_generate(self):
        """Test causal LM generation."""
        from kai.models.solar_open.modeling import SolarOpenForCausalLM

        config = get_mini_config()
        model = SolarOpenForCausalLM(config)
        model.eval()

        input_ids = torch.tensor([[1, 2, 3]])

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=config.pad_token_id,
                eos_token_id=config.eos_token_id,
            )

        assert outputs.shape[0] == 1
        assert outputs.shape[1] > input_ids.shape[1]
