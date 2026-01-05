#!/usr/bin/env python3
"""
Inference utilities for K-AI models.
Supports Solar Open 100B, K-EXAONE 236B, and more.
"""

import os
import sys

import torch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kai.inference import KAIInferenceEngine
from kai.registry import ModelRegistry


# Backward compatibility alias
class SolarOpenInference(KAIInferenceEngine):
    """Backward compatible wrapper for Solar Open inference.

    Use KAIInferenceEngine for new code.
    """

    def __init__(
        self,
        model_path: str,
        device: str | None = None,
        dtype: torch.dtype = torch.float16,
        max_length: int = 2048,  # Ignored, kept for compatibility
    ):
        super().__init__(
            model_path=model_path,
            model_type="solar_open",
            device=device,
            dtype=dtype,
        )


def quick_test(model_path: str, model_type: str | None = None):
    """Quick test of a model."""
    print("\n" + "=" * 50)
    print("Quick Model Test")
    print("=" * 50)

    engine = KAIInferenceEngine(model_path, model_type=model_type)
    print(f"Model type: {engine.model_type}")
    print(f"Device: {engine.device}")

    # Test simple generation
    print("\nTest 1: Simple text generation")
    prompt = "The meaning of life is"
    print(f"Prompt: {prompt}")
    response = engine.generate(prompt, max_new_tokens=50)
    print(f"Response: {response}")

    # Test chat
    print("\nTest 2: Chat completion")
    messages = [
        {"role": "user", "content": "Hello! Who are you?"},
    ]
    print(f"User: {messages[0]['content']}")
    response = engine.chat(messages, max_new_tokens=100)
    print(f"Assistant: {response}")

    print("\n" + "=" * 50)
    print("Test completed!")
    print("=" * 50)


def list_models():
    """List all available model types."""
    # Import all models to register them
    import kai.models.k_exaone  # noqa: F401
    import kai.models.solar_open  # noqa: F401

    print("\nAvailable K-AI model types:")
    for model_type in ModelRegistry.list_models():
        print(f"  - {model_type}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test K-AI model inference")
    parser.add_argument(
        "--model-path",
        type=str,
        default="./solar_open_mini",
        help="Path to the model directory",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        help="Model type (auto-detected if not specified)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available model types",
    )
    args = parser.parse_args()

    if args.list_models:
        list_models()
    else:
        quick_test(args.model_path, args.model_type)
