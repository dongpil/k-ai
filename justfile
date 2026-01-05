# Solar Open 100B - Development Commands
# Run `just --list` to see all available commands

# Set venv bin path
export PATH := justfile_directory() / ".venv/bin:" + env_var("PATH")

# Default recipe
default:
    @just --list

# Create virtual environment with uv
venv:
    uv venv

# Install all dependencies
install:
    uv pip install -r requirements.txt
    uv pip install -r requirements-dev.txt

# Install only production dependencies
install-prod:
    uv pip install -r requirements.txt

# Install development dependencies
install-dev:
    uv pip install -r requirements-dev.txt

# Run all linters
lint:
    @echo "Running ruff linter..."
    ruff check .
    @echo "Running ruff formatter check..."
    ruff format --check .
    @echo "Running mypy type checker..."
    mypy kai/ --ignore-missing-imports

# Fix linting issues automatically
lint-fix:
    @echo "Fixing with ruff..."
    ruff check --fix .
    ruff format .

# Run all tests
test:
    pytest tests/ -v

# Run tests with coverage
test-cov:
    pytest tests/ -v --cov=kai --cov-report=term-missing --cov-report=html

# Run quick tests (no model loading)
test-quick:
    pytest tests/ -v -m "not slow"

# Run all checks (lint + test)
check: lint test

# Create mini model with random weights for testing
# Usage: just create-model [model] [layers] [experts] [hidden]
# Models: solar_open (default), k_exaone, ax_k1, vaetki, hyperclova_omni, hyperclova_think
create-model model="solar_open" layers="2" experts="4" hidden="512":
    python create_random_weights.py \
        --model-type {{model}} \
        --output-dir ./test_weights/{{model}}_mini \
        --num-layers {{layers}} \
        --num-experts {{experts}} \
        --hidden-size {{hidden}}

# Create all 6 model types with default settings
create-all-models:
    just create-model solar_open
    just create-model k_exaone
    just create-model ax_k1
    just create-model vaetki
    just create-model hyperclova_omni
    just create-model hyperclova_think

# Run interactive CLI
chat model="./test_weights/solar_open_mini":
    python cli.py --model-path {{model}}

# Run inference test
test-inference model="./test_weights/solar_open_mini":
    python inference.py --model-path {{model}}

# Clean up generated files
clean:
    rm -rf __pycache__ */__pycache__ */*/__pycache__
    rm -rf .pytest_cache .mypy_cache .ruff_cache
    rm -rf *.egg-info build dist
    rm -rf htmlcov .coverage

# Clean everything including model weights
clean-all: clean
    rm -rf test_weights/

# Format code
format:
    ruff format .

# Check syntax only (no dependencies needed)
syntax-check:
    python -m py_compile kai/models/solar_open/configuration.py
    python -m py_compile kai/models/solar_open/modeling.py
    python -m py_compile cli.py
    python -m py_compile inference.py
    python -m py_compile create_random_weights.py
    @echo "All files have valid Python syntax!"

# Build package
build:
    python -m build

# CI pipeline (for GitHub Actions, etc.)
ci: install lint test

# Pre-commit checks
pre-commit: lint-fix test-quick
