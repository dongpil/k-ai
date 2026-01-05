#!/usr/bin/env python3
"""
Create random weights for K-AI models for testing purposes.
Since the actual weights are huge, we create random weights to test the model architecture.
"""

import argparse
import json
import os
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kai.models.ax_k1.configuration import AXK1Config
from kai.models.ax_k1.modeling import AXK1ForCausalLM
from kai.models.hyperclova_omni.configuration import HyperclovaOmniConfig
from kai.models.hyperclova_omni.modeling import HyperclovaOmniForCausalLM
from kai.models.hyperclova_think.configuration import HyperclovaThinkConfig
from kai.models.hyperclova_think.modeling import HyperclovaThinkForCausalLM
from kai.models.k_exaone.configuration import KExaoneConfig
from kai.models.k_exaone.modeling import KExaoneForCausalLM
from kai.models.solar_open.configuration import SolarOpenConfig
from kai.models.solar_open.modeling import SolarOpenForCausalLM
from kai.models.vaetki.configuration import VaetkiConfig
from kai.models.vaetki.modeling import VaetkiForCausalLM

MODEL_CLASSES = {
    "solar_open": (SolarOpenConfig, SolarOpenForCausalLM),
    "k_exaone": (KExaoneConfig, KExaoneForCausalLM),
    "ax_k1": (AXK1Config, AXK1ForCausalLM),
    "vaetki": (VaetkiConfig, VaetkiForCausalLM),
    "hyperclova_omni": (HyperclovaOmniConfig, HyperclovaOmniForCausalLM),
    "hyperclova_think": (HyperclovaThinkConfig, HyperclovaThinkForCausalLM),
}

# HuggingFace repo IDs for downloading tokenizers
MODEL_HF_REPOS = {
    "solar_open": "upstage/Solar-Open-100B",
    "k_exaone": "LGAI-EXAONE/K-EXAONE-236B-A23B",
    "ax_k1": "skt/A.X-K1",
    "vaetki": "NC-AI-consortium-VAETKI/VAETKI",
    "hyperclova_omni": "naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B",
    "hyperclova_think": "naver-hyperclovax/HyperCLOVAX-SEED-Think-32B",
}

# Tokenizer files to download (common patterns)
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
]


def download_tokenizer(model_type: str, output_dir: str) -> bool:
    """Download tokenizer files from HuggingFace."""
    if model_type not in MODEL_HF_REPOS:
        print(f"Warning: No HuggingFace repo configured for {model_type}")
        return False

    repo_id = MODEL_HF_REPOS[model_type]
    print(f"Downloading tokenizer from {repo_id}...")

    try:
        # Download only tokenizer files (ignore model weights)
        snapshot_download(
            repo_id=repo_id,
            local_dir=output_dir,
            allow_patterns=TOKENIZER_FILES,
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.gguf", "*.onnx"],
        )
        print(f"Tokenizer downloaded to {output_dir}")
        return True
    except Exception as e:
        print(f"Warning: Could not download tokenizer: {e}")
        print("Continuing without tokenizer...")
        return False


def create_mini_config(
    model_type: str,
    num_hidden_layers: int = 2,
    n_routed_experts: int = 4,
    vocab_size: int = 32000,
    hidden_size: int = 512,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    intermediate_size: int = 1024,
    moe_intermediate_size: int = 256,
):
    """Create a mini configuration for testing."""
    config_class, _ = MODEL_CLASSES[model_type]

    common_args = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "intermediate_size": intermediate_size,
        "moe_intermediate_size": moe_intermediate_size,
        "n_routed_experts": n_routed_experts,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 4096,
        "rope_theta": 10000.0,
        "pad_token_id": 2,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    # Model specific adjustments
    if model_type == "k_exaone":
        common_args["n_shared_experts"] = 1
        common_args["lllg_pattern"] = (1, 1)  # Simplified for mini model
        common_args["sliding_window"] = 32
        common_args["first_k_dense_replace"] = 0
    elif model_type == "solar_open":
        common_args["n_shared_experts"] = 1
        common_args["first_k_dense_replace"] = 0
    elif model_type == "ax_k1":
        common_args["n_shared_experts"] = 1
        common_args["first_k_dense_replace"] = 1  # Keep 1 dense layer
        if num_hidden_layers < 2:
            common_args["num_hidden_layers"] = 2  # Min 2 layers for AXK1 to have 1 dense + 1 moe
    elif model_type == "vaetki":
        common_args["n_shared_experts"] = 0
        common_args["first_k_dense_replace"] = 0
    elif model_type in ("hyperclova_omni", "hyperclova_think"):
        # Dense models - no MoE
        common_args["n_routed_experts"] = 0
        common_args["n_shared_experts"] = 0
        common_args["num_experts_per_tok"] = 0
        common_args["first_k_dense_replace"] = num_hidden_layers
        common_args["head_dim"] = hidden_size // num_attention_heads
        common_args["mlp_bias"] = False

    return config_class(**common_args)


def create_random_weights(
    config, model_type: str, output_dir: str, dtype: torch.dtype = torch.float16, download_tokenizer_flag: bool = True
):
    """Create random weights and save them."""
    print(f"Creating {model_type} model with config:")
    print(f"  - Hidden size: {config.hidden_size}")
    print(f"  - Num layers: {config.num_hidden_layers}")
    print(f"  - Num attention heads: {config.num_attention_heads}")
    print(f"  - Num KV heads: {config.num_key_value_heads}")
    print(f"  - Vocab size: {config.vocab_size}")
    print(f"  - Num routed experts: {config.n_routed_experts}")
    print(f"  - Num experts per token: {config.num_experts_per_tok}")
    print()

    _, model_class = MODEL_CLASSES[model_type]

    # Create model with random weights
    print("Initializing model (this may take a moment)...")
    model = model_class(config)
    model = model.to(dtype)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    config_path = os.path.join(output_dir, "config.json")
    config_dict = config.to_dict()
    config_dict["torch_dtype"] = str(dtype).split(".")[-1]
    config_dict["model_type"] = model_type

    # Removed auto_map to avoid AutoConfig loading errors during testing
    # Since we use ModelRegistry to load classes manually, we don't need it for this test.

    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    print(f"Saved config to {config_path}")

    # Save weights in safetensors format
    state_dict = {k: v.contiguous() for k, v in model.state_dict().items()}
    weights_path = os.path.join(output_dir, "model.safetensors")
    save_file(state_dict, weights_path)
    print(f"Saved weights to {weights_path}")

    # Save generation config
    gen_config = {
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
        "max_length": 2048,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
    }
    gen_config_path = os.path.join(output_dir, "generation_config.json")
    with open(gen_config_path, "w") as f:
        json.dump(gen_config, f, indent=2)
    print(f"Saved generation config to {gen_config_path}")

    # Download tokenizer from HuggingFace
    if download_tokenizer_flag:
        download_tokenizer(model_type, output_dir)

    print(f"\nModel saved to {output_dir}")
    print("You can load it with:")
    print(f'  model = AutoModelForCausalLM.from_pretrained("{output_dir}", trust_remote_code=True)')

    return model


def main():
    parser = argparse.ArgumentParser(description="Create random weights for K-AI models")
    parser.add_argument(
        "--model-type",
        type=str,
        default="solar_open",
        choices=list(MODEL_CLASSES.keys()),
        help="Model type to create",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: ./<model_type>_mini)",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="Number of transformer layers (default: 2)",
    )
    parser.add_argument(
        "--num-experts",
        type=int,
        default=4,
        help="Number of routed experts (default: 4)",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=512,
        help="Hidden size (default: 512)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Vocabulary size (default: 32000)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Data type for weights (default: float16)",
    )
    parser.add_argument(
        "--no-tokenizer",
        action="store_true",
        help="Skip downloading tokenizer from HuggingFace",
    )

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"./{args.model_type}_mini"

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    config = create_mini_config(
        model_type=args.model_type,
        num_hidden_layers=args.num_layers,
        n_routed_experts=args.num_experts,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
    )

    create_random_weights(config, args.model_type, args.output_dir, dtype, not args.no_tokenizer)


if __name__ == "__main__":
    main()
