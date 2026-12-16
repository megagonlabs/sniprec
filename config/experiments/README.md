# Main Experiment Configurations

This directory contains YAML configuration files for running experiments with the SnipRec system and various baselines.

## Configuration Fields

- `path_seeds`: Path to seed user reviews for user simulator (JSONL)
- `path_conversations` (optional): Path to pre-generated conversations (JSONL). Use it to run different recommenders on the same conversations.
- `label`: Experiment label for output directory
- `num_turns`: Number of conversation turns
- `first_question`: First system question
- `path_config`:
    - `user_simulator`: Path to user simulator config file (YAML)
    - `recommender`: Path to recommender config file (YAML)


## Example

`config/experiments/yelp_philadelphia/sniprec/gpt-4o-mini.yaml`:

```yaml
# SnipRec with query expansion on Yelp Philadelphia (GPT-4o mini, top 500 snippets)
path_seeds: data/yelp_philadelphia/split/eval.anonymized.gpt-4o-mini.jsonl
label: yelp_philadelphia/sniprec/gpt-4o-mini
num_turns: 5
first_question: "Hello, what category of restaurant are you looking for?"
path_config:
  user_simulator: config/user_simulator/yelp_philadelphia/gpt-4o-mini.yaml
  recommender: config/recommender/yelp_philadelphia/sniprec/gpt-4o-mini.yaml
```