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
# SnipRec with query expansion on Amazon Books (GPT-4o mini, top 1000 snippets)
path_seeds: data/amazon_books/split/eval.anonymized.gpt-4o-mini.jsonl
label: amazon_books/sniprec/gpt-4o-mini
num_turns: 5
first_question: "Hello, what category of book are you looking for?"
path_config:
  user_simulator: config/user_simulator/amazon_books/gpt-4o-mini.yaml
  recommender: config/recommender/amazon_books/sniprec/gpt-4o-mini.yaml
```

## Available Configurations

The files in `config/experiments/<dataset>/` are examples for three datasets (`yelp_philadelphia`, `amazon_books`, `amazon_clothing`) and two LLMs (`gpt-4o-mini`, `llama-v3p3-70b`). The recommender configurations have the same names in `config/recommender/<dataset>/`.

| Method | File |
| --- | --- |
| Document-level baseline | `baseline/doc.<llm>.yaml` |
| Sentence-level baseline | `baseline/sent.<llm>.yaml` |
| Snippet-level baseline | `baseline/snippet.<llm>.yaml` |
| SnipRec with query expansion | `sniprec/<llm>.yaml` |
| SnipRec without query expansion | `sniprec/<llm>.no-expansion.yaml` |

The number of retrieved texts (`top_k`) depends on the method, LLM, and dataset. The first line of each file shows the value.

The Llama configurations use the Fireworks API and require `FIREWORKS_API_KEY`. API providers retire models over time. If a model is not available, change `type` and `model_name` in the recommender and user simulator configurations:

- `gpt-4o-mini-2024-07-18`: OpenAI [shuts down this model](https://developers.openai.com/api/docs/deprecations) on 2027-01-14.
- `llama-v3p3-70b-instruct`: Fireworks [offers this model](https://docs.fireworks.ai/updates/changelog) only on dedicated deployments.

## Simulate Conversations

For experiments, we generate conversations with the following command:

```shell
uv run python scripts/simulate_conversations.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.yaml -o output/yelp_philadelphia/conv.gpt-4o-mini.gpt-4o-mini.json -j 10
uv run python scripts/simulate_conversations.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.yaml -o output/amazon_books/conv.gpt-4o-mini.gpt-4o-mini.json -j 10
uv run python scripts/simulate_conversations.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.yaml -o output/amazon_clothing/conv.gpt-4o-mini.gpt-4o-mini.json -j 10
```

## Baseline Experiments

Running experiments on 10 examples (`-n 10`) for sanity check.

### Document-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.yaml -n 10
```

### Sentence-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/sent.gpt-4o-mini.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/sent.gpt-4o-mini.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/sent.gpt-4o-mini.yaml -n 10
```

### Snippet-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/snippet.gpt-4o-mini.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/snippet.gpt-4o-mini.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/snippet.gpt-4o-mini.yaml -n 10
```

## SnipRec Experiments

### GPU-Enabled Experiments

```shell
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/gpt-4o-mini.no-expansion.yaml -n 10 --use-gpu

CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/yelp_philadelphia/sniprec/gpt-4o-mini.yaml -n 10 --use-gpu
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/gpt-4o-mini.yaml -n 10 --use-gpu
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_clothing/sniprec/gpt-4o-mini.yaml -n 10 --use-gpu
```

### Parallel Execution

```shell
# Multiple GPUs with parallel jobs
CUDA_VISIBLE_DEVICES=0,1,2 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/gpt-4o-mini.yaml -j 3 --use-gpu

# CPU-only parallel execution
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.yaml -j 10 -n 100
```

## Compute Metrics

`scripts/compute_metrics.py` computes Hits@k, the average position, and MRR from the CSV version of `log.jsonl`:

```shell
uv run python scripts/jsonl2csv.py -i output/<label>_<timestamp>/log.jsonl -o output/<label>_<timestamp>/log.csv
uv run python scripts/compute_metrics.py -i output/<label>_<timestamp>/log.csv --num-turns 5
```

The script prints one table for each tie-breaking method. Use the table `tie breaking = RANDOM` by default. The other tables show the best and worst case for items with the same score. Turns start at 0, so the row `turn = 4` has the values after 5 turns.

## Command Line Parameters

### Common Parameters

- `-n NUM`: Number of examples to run (for testing)
- `-j JOBS`: Number of parallel jobs
- `--use-gpu`: Enable GPU usage (SnipRec experiments only)

### Output

Experiments create timestamped output directories in `output/` containing:
- `log.jsonl`: Experiment results and metrics
- `exp_config.yaml`: Experiment configuration
- `user_simulator_config.yaml`: User simulator configuration
- `recommender_config.yaml`: Recommender configuration
