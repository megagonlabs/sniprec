# Experiments

This document provides detailed instructions for running experiments to evaluate the SnipRec system against baseline approaches.

## Overview

Experiments are configured using YAML configuration files in a three-tier structure:
- `config/experiments/` - Main experiment configurations
- `config/recommender/` - Recommender system configurations
- `config/user_simulator/` - User simulator configurations

## Experiment Configuration

Experiments are run using two main scripts:
- `run_experiments.py` - For SnipRec experiments with GPU support
- `run_baseline_experiments.py` - For baseline comparisons

### Configuration Structure

Each experiment configuration specifies:
- Dataset path and label
- Number of conversation turns
- First question template
- References to recommender and user simulator configs

Example experiment config:
```yaml
path_seeds: data/amazon_books/split-v1/val.anonymized.jsonl
label: amazon_books/sniprec/model-ask.gpt-4o-mini.v1
num_turns: 5
first_question: "Hello, which category of books are you looking for?"
path_config:
  user_simulator: config/user_simulator/amazon_books/gpt-4o-mini.v1.yaml
  recommender: config/recommender/amazon_books/sniprec/model-ask.gpt-4o-mini.v1.yaml
```

## Simulate Conversations

For experiments, we generate conversations with the following command:

```shell
uv run python scripts/simulate_conversations.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml -o output/yelp_philadelphia/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
uv run python scripts/simulate_conversations.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.yaml -o output/test/amazon_books/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
uv run python scripts/simulate_conversations.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.v1.yaml -o output/test/amazon_clothing/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
```

## Baseline Experiments

Running experiments on 10 examples (`-n 10`) for sanity check.

### Document-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.v1.yaml -n 10
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.v1.yaml -n 10
```

### Sentence-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/sent.gpt-4o-mini.v1.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/sent.gpt-4o-mini.v1.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/sent.gpt-4o-mini.v1.yaml -n 10
```

### Snippet-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/snippet.gpt-4o-mini.v1.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/snippet.gpt-4o-mini.v1.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/snippet.gpt-4o-mini.v1.yaml -n 10
```

See also `scripts/run_baseline_experiments_*.sh` for batch experiment execution.

## SnipRec Experiments

### GPU-Enabled Experiments

```shell
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v1.noexp.yaml -n 10 --use-gpu

CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v1.yaml -n 10 --use-gpu
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v1.yaml -n 10 --use-gpu
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_clothing/sniprec/model-ask.gpt-4o-mini.v1.yaml -n 10 --use-gpu
```

### Parallel Execution

```shell
# Multiple GPUs with parallel jobs
CUDA_VISIBLE_DEVICES=0,1,2 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v1.yaml -j 3 --use-gpu

# CPU-only parallel execution
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.yaml -j 10 -n 100
```

See also `scripts/run_sniprec_experiments_*.sh` for batch experiment execution.

## Command Line Parameters

### Common Parameters

- `-n NUM`: Number of examples to run (for testing)
- `-j JOBS`: Number of parallel jobs
- `--use-gpu`: Enable GPU usage (SnipRec experiments only)
- `--dry-run`: Estimate costs without running experiments

### Output

Experiments create timestamped output directories in `output/` containing:
- `log.jsonl`: Experiment results and metrics
- `exp_config.yaml`: Experiment configuration
- `user_simulator_config.yaml`: User simulator configuration
- `recommender_config.yaml`: Recommender configuration
