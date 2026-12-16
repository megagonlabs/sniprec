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
# Asked by model
# Question: rephrased to narrow down the search space
# Parser: improved (v1)
# Expander: opposite, support, paraphrase
# Retrieval: Top 1000, weighted by RRF
# Validator: Reranking, min entailment 0.2
path_seeds: data/amazon_books/split-v1/eval.anonymized.gpt-4o-mini.jsonl
label: test/amazon_books/sniprec/model-ask.gpt-4o-mini.v3
num_turns: 5
first_question: "Hello, which category of books are you looking for?"
path_config:
  user_simulator: config/user_simulator/amazon_books/gpt-4o-mini.v1.yaml
  recommender: config/recommender/amazon_books/sniprec/model-ask.gpt-4o-mini.v3.yaml
```

## Configurations in the Paper

The tables list the configuration of each result in Table 2 of the [paper](https://arxiv.org/abs/2411.06064). The experiment configuration is `config/experiments/<dataset>/<group>/<name>.test.yaml`. The recommender configuration is `config/recommender/<dataset>/<group>/<name>.yaml`. `<group>` is `baseline` for Document, Sentence, and Snippet, and `sniprec` for SnipRec. `k` is the value of `top_k` in the recommender configuration. Hits@10 is the value in the paper after 5 turns on the test split.

### GPT-4o mini

| Dataset | Method | `<name>` | k | Hits@10 |
| --- | --- | --- | ---: | ---: |
| `yelp_philadelphia` | Document | `doc.gpt-4o-mini.v1` | 100 | 0.283 |
| `yelp_philadelphia` | Sentence | `sent.gpt-4o-mini.v2` | 500 | 0.386 |
| `yelp_philadelphia` | Snippet | `snippet.gpt-4o-mini.v3` | 1000 | 0.414 |
| `yelp_philadelphia` | SnipRec | `model-ask.gpt-4o-mini.v2.noexp` | 500 | 0.454 |
| `yelp_philadelphia` | SnipRec + Expansion | `model-ask.gpt-4o-mini.v2` | 500 | 0.464 |
| `amazon_books` | Document | `doc.gpt-4o-mini.v1` | 100 | 0.422 |
| `amazon_books` | Sentence | `sent.gpt-4o-mini.v1` | 100 | 0.479 |
| `amazon_books` | Snippet | `snippet.gpt-4o-mini.v3` | 1000 | 0.504 |
| `amazon_books` | SnipRec | `model-ask.gpt-4o-mini.v3.noexp` | 1000 | 0.552 |
| `amazon_books` | SnipRec + Expansion | `model-ask.gpt-4o-mini.v3` | 1000 | 0.545 |
| `amazon_clothing` | Document | `doc.gpt-4o-mini.v1` | 100 | 0.167 |
| `amazon_clothing` | Sentence | `sent.gpt-4o-mini.v3` | 1000 | 0.192 |
| `amazon_clothing` | Snippet | `snippet.gpt-4o-mini.v2` | 500 | 0.212 |
| `amazon_clothing` | SnipRec | `model-ask.gpt-4o-mini.v3.noexp` | 1000 | 0.253 |
| `amazon_clothing` | SnipRec + Expansion | `model-ask.gpt-4o-mini.v2` | 500 | 0.232 |

### Llama 3.3 70B

| Dataset | Method | `<name>` | k | Hits@10 |
| --- | --- | --- | ---: | ---: |
| `yelp_philadelphia` | Document | `doc.llama-v3p3-70b.v1` | 100 | 0.257 |
| `yelp_philadelphia` | Sentence | `sent.llama-v3p3-70b.v1` | 100 | 0.396 |
| `yelp_philadelphia` | Snippet | `snippet.llama-v3p3-70b.v1` | 100 | 0.415 |
| `yelp_philadelphia` | SnipRec | `model-ask.llama-v3p3-70b.v2.noexp` | 500 | 0.438 |
| `yelp_philadelphia` | SnipRec + Expansion | `model-ask.llama-v3p3-70b.v2` | 500 | 0.459 |
| `amazon_books` | Document | `doc.llama-v3p3-70b.v1` | 100 | 0.360 |
| `amazon_books` | Sentence | `sent.llama-v3p3-70b.v3` | 1000 | 0.422 |
| `amazon_books` | Snippet | `snippet.llama-v3p3-70b.v2` | 500 | 0.453 |
| `amazon_books` | SnipRec | `model-ask.llama-v3p3-70b.v3.noexp` | 1000 | 0.495 |
| `amazon_books` | SnipRec + Expansion | `model-ask.llama-v3p3-70b.v3` | 1000 | 0.513 |
| `amazon_clothing` | Document | `doc.llama-v3p3-70b.v1` | 100 | 0.170 |
| `amazon_clothing` | Sentence | `sent.llama-v3p3-70b.v3` | 1000 | 0.191 |
| `amazon_clothing` | Snippet | `snippet.llama-v3p3-70b.v1` | 100 | 0.208 |
| `amazon_clothing` | SnipRec | `model-ask.llama-v3p3-70b.v3.noexp` | 1000 | 0.249 |
| `amazon_clothing` | SnipRec + Expansion | `model-ask.llama-v3p3-70b.v3` | 1000 | 0.254 |

The Llama configurations use the Fireworks API. Set `FIREWORKS_API_KEY` before running them.

The providers retire the models of the paper:

- `gpt-4o-mini-2024-07-18`: OpenAI [shuts down this model](https://developers.openai.com/api/docs/deprecations) on 2027-01-14.
- `llama-v3p3-70b-instruct`: Fireworks [removed this model from its serverless API](https://docs.fireworks.ai/updates/changelog) on 2026-05-14. The model requires a dedicated deployment.

To use a different model, change `model_name` in the recommender and user simulator configurations. The scores of a different model are not comparable with the paper.

The scores of a new run can differ from the paper. The LLM output is not fully deterministic, and the preprocessing calls an LLM to create the snippets and the anonymized reviews.

## Simulate Conversations

For experiments, we generate conversations with the following command:

```shell
uv run python scripts/simulate_conversations.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.test.yaml -o output/test/yelp_philadelphia/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
uv run python scripts/simulate_conversations.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.test.yaml -o output/test/amazon_books/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
uv run python scripts/simulate_conversations.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.v1.test.yaml -o output/test/amazon_clothing/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
```

## Baseline Experiments

Running experiments on 10 examples (`-n 10`) for sanity check.

### Document-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.test.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.test.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.v1.test.yaml -n 10
```

### Sentence-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/sent.gpt-4o-mini.v2.test.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/sent.gpt-4o-mini.v1.test.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/sent.gpt-4o-mini.v3.test.yaml -n 10
```

### Snippet-Level Baseline

```shell
# Yelp Philadelphia
uv run python scripts/run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/snippet.gpt-4o-mini.v3.test.yaml -n 10

# Amazon Books
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/snippet.gpt-4o-mini.v3.test.yaml -n 10

# Amazon Clothing
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_clothing/baseline/snippet.gpt-4o-mini.v2.test.yaml -n 10
```

## SnipRec Experiments

### GPU-Enabled Experiments

```shell
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v3.noexp.test.yaml -n 10 --use-gpu

CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v2.test.yaml -n 10 --use-gpu
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v3.test.yaml -n 10 --use-gpu
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiments.py config/experiments/amazon_clothing/sniprec/model-ask.gpt-4o-mini.v2.test.yaml -n 10 --use-gpu
```

### Parallel Execution

```shell
# Multiple GPUs with parallel jobs
CUDA_VISIBLE_DEVICES=0,1,2 uv run python scripts/run_experiments.py config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v3.test.yaml -j 3 --use-gpu

# CPU-only parallel execution
uv run python scripts/run_baseline_experiments.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.test.yaml -j 10 -n 100
```

## Compute Metrics

`scripts/compute_metrics.py` computes the metrics of the paper from the CSV version of `log.jsonl`:

```shell
uv run python scripts/jsonl2csv.py -i output/<label>_<timestamp>/log.jsonl -o output/<label>_<timestamp>/log.csv
uv run python scripts/compute_metrics.py -i output/<label>_<timestamp>/log.csv --num-turns 5
```

The script prints one table for each tie-breaking method. The values in the paper are in the table `tie breaking = RANDOM`. Turns start at 0, so the row `turn = 4` has the values after 5 turns.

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
