#!/usr/bin/env python3
from setuptools import find_packages, setup

setup(
    name="solar-open-100b",
    version="0.1.0",
    description="Solar Open 100B MoE Model - Inference Code",
    author="Upstage AI",
    author_email="contact@upstage.ai",
    url="https://huggingface.co/upstage/Solar-Open-100B",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.45.0",
        "safetensors>=0.4.0",
        "sentencepiece>=0.1.99",
        "accelerate>=0.25.0",
    ],
    entry_points={
        "console_scripts": [
            "solar-chat=cli:main",
            "solar-create-weights=create_random_weights:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
