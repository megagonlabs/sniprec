# Main Experiment Configurations

This directory contains YAML configuration files for running experiments with the SnipRec system and various baselines.

## Configuration Fields

- `path_seeds`: Path to seed user reviews for user simulator (JSONL)
- `path_conversations`:  (optional): Path to pre-generated conversations for reproducibility (JSONL)
- `label`: Experiment label for output directory
- `num_turns`: Number of conversation turns
- `first_question`: First system question
- `path_config`:
    - `user_simulator`: Path to user simulator config file (YAML)
    - `recommender`: Path to recommender config file (YAML)


## Example

`config/experiments/yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v1.yaml`:

```yaml
path_seeds: data/yelp_philadelphia/split-v1/val.anonymized.gpt-4o-mini.jsonl
path_conversations: output/yelp_philadelphia/conv.gpt-4o-mini.gpt-4o-mini.v1.json
label: yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v1
num_turns: 5
first_question: "Hello, which category of restaurants are you looking for?"
path_config:
  user_simulator: config/user_simulator/yelp_philadelphia/gpt-4o-mini.v1.yaml
  recommender: config/recommender/yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v1.yaml
```