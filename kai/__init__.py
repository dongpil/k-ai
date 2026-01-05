"""
K-AI: Korean AI Multi-Model Inference Framework

Supports multiple Korean large language models:
- Solar-Open-100B (Upstage)
- K-EXAONE-236B (LG AI Research)
- A.X-K1 (SKT)
- VAETKI (NC Soft)
"""

from kai.registry import ModelRegistry

__version__ = "0.1.0"
__all__ = ["ModelRegistry"]
