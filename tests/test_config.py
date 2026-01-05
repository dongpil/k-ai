"""Tests for SolarOpenConfig."""


class TestSolarOpenConfig:
    """Test cases for SolarOpenConfig."""

    def test_config_default_values(self):
        """Test that config has correct default values."""
        from kai.models.solar_open.configuration import SolarOpenConfig

        config = SolarOpenConfig()

        assert config.vocab_size == 196608
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 48
        assert config.num_attention_heads == 64
        assert config.num_key_value_heads == 8
        assert config.intermediate_size == 10240
        assert config.moe_intermediate_size == 1280
        assert config.n_routed_experts == 128
        assert config.n_shared_experts == 1
        assert config.num_experts_per_tok == 8
        assert config.max_position_embeddings == 131072
        assert config.rope_theta == 1000000.0

    def test_config_custom_values(self):
        """Test that config accepts custom values."""
        from kai.models.solar_open.configuration import SolarOpenConfig

        config = SolarOpenConfig(
            vocab_size=32000,
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            n_routed_experts=8,
            num_experts_per_tok=2,
        )

        assert config.vocab_size == 32000
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 4
        assert config.num_attention_heads == 8
        assert config.num_key_value_heads == 2
        assert config.n_routed_experts == 8
        assert config.num_experts_per_tok == 2

    def test_config_model_type(self):
        """Test that model_type is set correctly."""
        from kai.models.solar_open.configuration import SolarOpenConfig

        config = SolarOpenConfig()
        assert config.model_type == "solar_open"

    def test_config_to_dict(self):
        """Test that config can be converted to dict."""
        from kai.models.solar_open.configuration import SolarOpenConfig

        config = SolarOpenConfig(hidden_size=256)
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict["hidden_size"] == 256
        assert config_dict["model_type"] == "solar_open"

    def test_config_from_dict(self):
        """Test that config can be created from dict."""
        from kai.models.solar_open.configuration import SolarOpenConfig

        config_dict = {
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
        }
        config = SolarOpenConfig(**config_dict)

        assert config.hidden_size == 256
        assert config.num_hidden_layers == 2
        assert config.vocab_size == 1000
