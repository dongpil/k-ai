"""Tests for HyperCLOVA models."""

import pytest
import torch


def get_hyperclova_omni_mini_config():
    """Get a minimal HyperCLOVA Omni config for testing."""
    from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig

    return HyperclovaOmniConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )


def get_hyperclova_think_mini_config():
    """Get a minimal HyperCLOVA Think config for testing."""
    from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig

    return HyperclovaThinkConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )


class TestHyperclovaOmniConfig:
    """Test cases for HyperclovaOmniConfig."""

    def test_config_default_values(self):
        """Test that config has correct default values."""
        from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig

        config = HyperclovaOmniConfig()

        assert config.vocab_size == 200704
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 36
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 8
        assert config.intermediate_size == 12288
        assert config.head_dim == 128
        assert config.max_position_embeddings == 8192
        assert config.rope_theta == 5000000.0
        assert config.rms_norm_eps == 1e-6

    def test_config_is_dense(self):
        """Test that config has no MoE parameters."""
        from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig

        config = HyperclovaOmniConfig()

        assert config.n_routed_experts == 0
        assert config.n_shared_experts == 0
        assert config.num_experts_per_tok == 0

    def test_config_model_type(self):
        """Test that model_type is set correctly."""
        from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig

        config = HyperclovaOmniConfig()
        assert config.model_type == "hyperclova_omni"


class TestHyperclovaThinkConfig:
    """Test cases for HyperclovaThinkConfig."""

    def test_config_default_values(self):
        """Test that config has correct default values."""
        from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig

        config = HyperclovaThinkConfig()

        assert config.vocab_size == 128256
        assert config.hidden_size == 5120
        assert config.num_hidden_layers == 72
        assert config.num_attention_heads == 40
        assert config.num_key_value_heads == 8
        assert config.intermediate_size == 24192
        assert config.head_dim == 128  # 5120 / 40 = 128
        assert config.max_position_embeddings == 131072
        assert config.rope_theta == 50000000.0

    def test_config_is_dense(self):
        """Test that config has no MoE parameters."""
        from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig

        config = HyperclovaThinkConfig()

        assert config.n_routed_experts == 0
        assert config.n_shared_experts == 0
        assert config.num_experts_per_tok == 0

    def test_config_model_type(self):
        """Test that model_type is set correctly."""
        from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig

        config = HyperclovaThinkConfig()
        assert config.model_type == "hyperclova_think"


class TestHyperclovaOmniMLP:
    """Test cases for HyperclovaOmniMLP."""

    def test_mlp_forward(self):
        """Test MLP forward pass."""
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniMLP

        config = get_hyperclova_omni_mini_config()
        mlp = HyperclovaOmniMLP(config)

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)

        output = mlp(x)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestHyperclovaOmniAttention:
    """Test cases for HyperclovaOmniAttention."""

    def test_attention_forward(self):
        """Test attention forward pass."""
        from kai.core.rope import BaseRotaryEmbedding
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniAttention

        config = get_hyperclova_omni_mini_config()
        attention = HyperclovaOmniAttention(config, layer_idx=0)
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


class TestHyperclovaOmniDecoderLayer:
    """Test cases for HyperclovaOmniDecoderLayer."""

    def test_decoder_layer_forward(self):
        """Test decoder layer forward pass."""
        from kai.core.rope import BaseRotaryEmbedding
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniDecoderLayer

        config = get_hyperclova_omni_mini_config()
        layer = HyperclovaOmniDecoderLayer(config, layer_idx=0)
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
class TestHyperclovaOmniModel:
    """Test cases for full HyperclovaOmni model."""

    def test_model_forward(self):
        """Test model forward pass."""
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniModel

        config = get_hyperclova_omni_mini_config()
        model = HyperclovaOmniModel(config)
        model.eval()

        batch_size = 2
        seq_len = 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert not torch.isnan(outputs.last_hidden_state).any()


@pytest.mark.slow
class TestHyperclovaOmniForCausalLM:
    """Test cases for HyperclovaOmniForCausalLM."""

    def test_causal_lm_forward(self):
        """Test causal LM forward pass."""
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniForCausalLM

        config = get_hyperclova_omni_mini_config()
        model = HyperclovaOmniForCausalLM(config)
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
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniForCausalLM

        config = get_hyperclova_omni_mini_config()
        model = HyperclovaOmniForCausalLM(config)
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
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniForCausalLM

        config = get_hyperclova_omni_mini_config()
        model = HyperclovaOmniForCausalLM(config)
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


class TestHyperclovaThinkMLP:
    """Test cases for HyperclovaThinkMLP."""

    def test_mlp_forward(self):
        """Test MLP forward pass."""
        from kai.models.hyperclova_think.modeling import HyperclovaThinkMLP

        config = get_hyperclova_think_mini_config()
        mlp = HyperclovaThinkMLP(config)

        batch_size = 2
        seq_len = 8
        x = torch.randn(batch_size, seq_len, config.hidden_size)

        output = mlp(x)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestHyperclovaThinkAttention:
    """Test cases for HyperclovaThinkAttention."""

    def test_attention_forward(self):
        """Test attention forward pass."""
        from kai.core.rope import BaseRotaryEmbedding
        from kai.models.hyperclova_think.modeling import HyperclovaThinkAttention

        config = get_hyperclova_think_mini_config()
        attention = HyperclovaThinkAttention(config, layer_idx=0)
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


class TestHyperclovaThinkDecoderLayer:
    """Test cases for HyperclovaThinkDecoderLayer."""

    def test_decoder_layer_forward(self):
        """Test decoder layer forward pass."""
        from kai.core.rope import BaseRotaryEmbedding
        from kai.models.hyperclova_think.modeling import HyperclovaThinkDecoderLayer

        config = get_hyperclova_think_mini_config()
        layer = HyperclovaThinkDecoderLayer(config, layer_idx=0)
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
class TestHyperclovaThinkModel:
    """Test cases for full HyperclovaThink model."""

    def test_model_forward(self):
        """Test model forward pass."""
        from kai.models.hyperclova_think.modeling import HyperclovaThinkModel

        config = get_hyperclova_think_mini_config()
        model = HyperclovaThinkModel(config)
        model.eval()

        batch_size = 2
        seq_len = 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert not torch.isnan(outputs.last_hidden_state).any()


@pytest.mark.slow
class TestHyperclovaThinkForCausalLM:
    """Test cases for HyperclovaThinkForCausalLM."""

    def test_causal_lm_forward(self):
        """Test causal LM forward pass."""
        from kai.models.hyperclova_think.modeling import HyperclovaThinkForCausalLM

        config = get_hyperclova_think_mini_config()
        model = HyperclovaThinkForCausalLM(config)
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
        from kai.models.hyperclova_think.modeling import HyperclovaThinkForCausalLM

        config = get_hyperclova_think_mini_config()
        model = HyperclovaThinkForCausalLM(config)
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
        from kai.models.hyperclova_think.modeling import HyperclovaThinkForCausalLM

        config = get_hyperclova_think_mini_config()
        model = HyperclovaThinkForCausalLM(config)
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


class TestModelRegistry:
    """Test model registry for HyperCLOVA models."""

    def test_hyperclova_omni_registered(self):
        """Test that HyperCLOVA Omni is registered."""
        import kai.models.hyperclova_omni  # noqa: F401
        from kai.registry import ModelRegistry

        assert ModelRegistry.is_registered("hyperclova_omni")

    def test_hyperclova_think_registered(self):
        """Test that HyperCLOVA Think is registered."""
        import kai.models.hyperclova_think  # noqa: F401
        from kai.registry import ModelRegistry

        assert ModelRegistry.is_registered("hyperclova_think")

    def test_get_hyperclova_omni_classes(self):
        """Test getting HyperCLOVA Omni classes from registry."""
        import kai.models.hyperclova_omni  # noqa: F401
        from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig
        from kai.models.hyperclova_omni.modeling import HyperclovaOmniForCausalLM, HyperclovaOmniModel
        from kai.registry import ModelRegistry

        assert ModelRegistry.get_config_class("hyperclova_omni") == HyperclovaOmniConfig
        assert ModelRegistry.get_model_class("hyperclova_omni") == HyperclovaOmniModel
        assert ModelRegistry.get_causal_lm_class("hyperclova_omni") == HyperclovaOmniForCausalLM

    def test_get_hyperclova_think_classes(self):
        """Test getting HyperCLOVA Think classes from registry."""
        import kai.models.hyperclova_think  # noqa: F401
        from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig
        from kai.models.hyperclova_think.modeling import HyperclovaThinkForCausalLM, HyperclovaThinkModel
        from kai.registry import ModelRegistry

        assert ModelRegistry.get_config_class("hyperclova_think") == HyperclovaThinkConfig
        assert ModelRegistry.get_model_class("hyperclova_think") == HyperclovaThinkModel
        assert ModelRegistry.get_causal_lm_class("hyperclova_think") == HyperclovaThinkForCausalLM
