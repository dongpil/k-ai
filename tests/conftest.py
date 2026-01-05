"""Pytest configuration and fixtures."""

import os
import sys

import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def mini_config():
    """Fixture for minimal Solar Open model config."""
    from kai.models.solar_open.configuration import SolarOpenConfig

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
        first_k_dense_replace=0,
    )


@pytest.fixture
def k_exaone_config():
    """Fixture for minimal K-EXAONE model config."""
    from kai.models.k_exaone.configuration import KExaoneConfig

    return KExaoneConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=4,  # Need 4 layers for LLLG pattern (3+1)
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        first_k_dense_replace=0,
        lllg_pattern=(3, 1),
        sliding_window=32,
    )


@pytest.fixture
def hyperclova_omni_config():
    """Fixture for minimal HyperCLOVA Omni model config."""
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


@pytest.fixture
def hyperclova_think_config():
    """Fixture for minimal HyperCLOVA Think model config."""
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


@pytest.fixture
def sample_input_ids(mini_config):
    """Fixture for sample input IDs."""
    import torch

    batch_size = 2
    seq_len = 8
    return torch.randint(0, mini_config.vocab_size, (batch_size, seq_len))
