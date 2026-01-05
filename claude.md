## Introduction
K-AI Models 정보를 가져와서 각각의 모델을 인퍼런스할 수 있도록 처리한다.

## Models
### Naver
- https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B
- https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B

### Upstage
- https://huggingface.co/upstage/Solar-Open-100B

### SKT
- https://huggingface.co/skt/A.X-K1

### NC
- https://huggingface.co/NC-AI-consortium-VAETKI/VAETKI

### LG
- https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B

## Process
1. 허깅페이스에서 인퍼런스 코드와 설정만 가져와서 코드를 완성한다.
2. 웨이트는 파일이 크기 때문에 랜덤한 웨이트로 만들고 실행가능하도록 준비만한다.
3. 인터렉티브한 cli 를 만들어서 제공한다.

## Development Commands (justfile)

### Setup
```bash
just install        # Install all dependencies (prod + dev)
just install-prod   # Install production dependencies only
just install-dev    # Install development dependencies only
```

### Linting & Formatting
```bash
just lint           # Run all linters (ruff check, ruff format, mypy)
just lint-fix       # Auto-fix linting issues
just format         # Format code with ruff
```

### Testing
```bash
just test           # Run all tests
just test-quick     # Run quick tests (skip slow model tests)
just test-cov       # Run tests with coverage report
```

### CI/CD
```bash
just check          # Run lint + test
just ci             # Full CI pipeline (install + lint + test)
just pre-commit     # Pre-commit checks (lint-fix + test-quick)
```

### Model Operations
```bash
# Models are saved to ./test_weights/<model_type>_mini/
# Models: solar_open (default), k_exaone, ax_k1, vaetki, hyperclova_omni, hyperclova_think
# Usage: just create-model [model] [layers] [experts] [hidden]
just create-model                              # Create solar_open mini model (default)
just create-model k_exaone                     # Create k_exaone mini model
just create-model ax_k1 4                      # Create ax_k1 with 4 layers
just create-model vaetki 2 4 1024              # Create vaetki with custom hidden size
just create-model hyperclova_omni              # Create HyperCLOVA Omni 8B mini model
just create-model hyperclova_think             # Create HyperCLOVA Think 32B mini model
just create-all-models                         # Create all 6 model types
just chat                                      # Run interactive CLI (uses ./test_weights/solar_open_mini)
just test-inference                            # Test inference
```

### Cleanup
```bash
just clean          # Clean generated files
just clean-all      # Clean everything including model weights
```

## Code Quality Rules

After making changes, ALWAYS run:
1. `just lint-fix` - Fix any linting issues
2. `just test` - Ensure all tests pass

Before committing:
```bash
just pre-commit
```
