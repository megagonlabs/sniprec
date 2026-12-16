# Recommender System Configurations

This directory contains YAML configuration files for recommender system setups used in experiments.

## Configuration Fields (SnipRec)

- `type`: Recommender system type (e.g., "model_ask")
- `llm`: LLM configuration for the recommender
  - `type`: LLM provider ("openai" or "fireworks")
  - `model_name`: Specific model version (e.g., gpt-4o-mini-2024-07-18)
  - `params`: Model parameters (temperature, max_tokens, seed)
  - `system_message`: System prompt for the recommender
  - `prompt`: Main prompt template with conversation context
- `query_parser`: LLM configuration for extracting intents from user responses
  - `type`: LLM provider
  - `model_name`: Model version for intent parsing
  - `params`: Model parameters
  - `system_message`: System prompt for parsing task
  - `prompt`: Template for intent extraction with examples
- `query_expander`: LLM configurations for query expansion
  - `opposite`: Generate "opposite" expansion
  - `support`: Generate "support" expansion
  - `paraphrase`: Generate "paraphrase" expansion
- `encoder`: Embedding model configuration for query (This should be the same as the snippet encoder used in preprocessing)
  - `type`: Encoder type (only "sentence-transformer" is supported)
  - `model_name`: Embedding model name (e.g., "BAAI/bge-base-en-v1.5")
- `index`: FAISS index configuration for snippet retrieval
  - `type`: Index type (e.g., "faiss")
  - `target`: Target data type ("snippet")
  - `top_k`: Number of top results to retrieve
  - `path_*`: Paths to index files, mappings, and data
- `validator`: NLI model for validating snippet relevance
  - `type`: Validator type (only "huggingface-nli" is supported)
  - `mode`: Validation mode ("reranking")
  - `min_entailment`: Minimum entailment score threshold
  - `model_name`: NLI model name
  - `batch_size`: Processing batch size
- `scorer`: Score combination method
  - `type`: Scoring algorithm (e.g., "RRF" for reciprocal rank fusion)
  - `k`: RRF parameter

### Example (SnipRec)

<details>
  <summary>`config/recommender/yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v2.yaml` (Click to expand)</summary>

```yaml
# Question: rephrased to narrow down the search space
# Parser: improved (v1)
# Expander: opposite, support, paraphrase
# Retrieval: Top 500, weighted by RRF
# Validator: Reranking, min entailment 0.2
type: model_ask
llm:
  type: openai
  model_name: gpt-4o-mini-2024-07-18
  params:
    temperature: 0
    max_tokens: 1024
    seed: 0
  system_message: "You are a Recommender chatting with a Seeker to provide restaurant recommendation. Your task is to ask questions for understanding the Seeker's preference."
  prompt: |-
    # Role-Play Task: Recommender
    You will play the role of a Recommender helping a Seeker find a restaurant that suits the Seeker's preferences.

    Based on the conversation log provided below, identify the most relevant aspect of the Seeker's preferences that will help refine the search for a suitable restaurant. Your question should focus only on one topic. Do not ask about multiple topics at once.

    **Dialogue Context:**
    {context}
    Recommender:

    Now, generate a response in the role of the Recommender.

    **Response Guidelines:**

    - Your response should be concise, typically one sentence. Avoid asking multiple questions at once.
    - Do not ask for a restaurant name or any personal or street names.
query_parser:
  type: openai
  model_name: gpt-4o-mini-2024-07-18
  params:
    temperature: 0
    max_tokens: 1024
    seed: 0
  system_message: "You are a helpful assistant."
  prompt: |-
    You are provided with a pair of a question and a response related to restaurant recommendations. The question asks about preferences for a restaurant, and the response may provide specific information about the user's preferences or indicate that there is no particular preference.

    **Your task:**

    1. **Extract Intents:** Identify any stated preferences or dislikes about restaurants in the response.
    2. **Convert to Requirement Statements:** Write short, complete sentences that objectively describe a requirement for the restaurant search. Avoid using subjective phrases like "the user likes" or "the user wants." Instead, write factual statements.
    3. **Annotate:**
        - `prop`: A brief description of the restaurant feature the user prefers or dislikes.
        - `sentiment`: `preference` or `dislike`.

    **Example 1:**

    Input:

    - Question: "What kind of ambiance are you looking for in a restaurant?"
    - Response: "I want a lively spot with good music and maybe outdoor seating. I'm not into anything too formal."
    - Known intents: None

    Output:

    ```
    [
        Intent(prop="the place is lively", sentiment="preference"),
        Intent(prop="the place has good music", sentiment="preference"),
        Intent(prop="the place has outdoor seating", sentiment="preference"),
        Intent(prop="the place is too formal", sentiment="dislike")
    ]

    **Example 2:**

    Input:

    - Question: "Any preferences for the type of cuisine?"
    - Response: "I love Burritos!"
    - Known intents: None

    Output:

    ```
    [
        Intent(prop="burritos are served", sentiment="preference")
    ]
    ```


    **Example 3:**

    Input:

    - Question: "Do you need parking spots at the restaurant?"
    - Response: "Parking isn't really an issue for me. I'm just looking for a cozy cafe."
    - Known intents:
        - preference
            - this place is a cafe.
            - the atmosphere is cozy.

    Output:

    ```
    []
    ```


    **Example 4:**

    Input:

    - Question: "Do you like cafes that are known for their desserts?"
    - Response: "I'm not specifically looking for desserts."
    - Known intents: None

    Output:
    ```
    []
    ```

    **Guidelines:**

    - Disregard information in the response that doesn't express a preference or dislike.
    - Annotate only clear and specific intents.
    - Each intent should address a single topic; separate multiple topics into individual intents.
    - Known intents (listed in the provided set) should not be repeated. Ensure that any new intent you extract is distinct and does not overlap with the known intents.
    - If the response is vague or indicates no specific preference (e.g., "I'm open to...", "I'm not specifically looking for..."), return an empty list (`[]`).

    **Analyze the following question-response pair:**

    - Question: "{question}"
    - Response: "{response}"
    - Known intents: {intents}
query_expander:
  opposite:
    type: openai
    model_name: gpt-4o-mini-2024-07-18
    params:
      temperature: 0
      max_tokens: 1024
      seed: 0
    system_message: "You are a helpful assistant."
    prompt: |-
      Generate the sentence of opposite meaning in restaurant domain following the examples.

      <example>
      What's the opposite of this sentence: "this place has sweet options like Cannolis"
      This place lacks sweet options like Cannolis.

      What's the opposite of this sentence: "this place is too crowded."
      This place is very spacious.
      <\\example>

      What's the opposite of this sentence: "{sentence}"
  support:
    type: openai
    model_name: gpt-4o-mini-2024-07-18
    params:
      temperature: 0
      max_tokens: 1024
      seed: 0
    system_message: "You are a helpful assistant."
    prompt: |-
      Generate a sentence that could serve as evidence for a given sentence.
      The sentence should be an atomic, simple, short and coherent sentence that contain factual descriptions or subjective opinions related to a specific aspect of the restaurant.

      <example>
      Given sentence: "the restaurant is located in a bad neighborhood"
      the restaurant is near bad crime area.

      Given sentence: "the place is vegetarian-friendly."
      the menu contains some veggie options.

      Given sentence: "the place is good for family dinner."
      high chairs are available.
      <\\example>

      Given sentence: "{sentence}"
  paraphrase:
    type: openai
    model_name: gpt-4o-mini-2024-07-18
    params:
      temperature: 0
      max_tokens: 1024
      seed: 0
    system_message: "You are a helpful assistant."
    prompt: |-
      Paraphrase a given sentence.
      The sentence should be an atomic, simple, short and coherent sentence that contain factual descriptions or subjective opinions related to a specific aspect of the restaurant.

      Paraphrase this sentence: "{sentence}"
encoder:
  type: sentence-transformer
  model_name: BAAI/bge-base-en-v1.5
index:
  type: faiss
  target: snippet
  top_k: 500
  path_index: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.faiss
  path_ids: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.snippet_ids.pkl
  path_id2iids: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.sid2iids.pkl
  path_iid2ids: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.iid2sids.pkl
  path_id2rids: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.sid2rids.pkl
  path_rid2ids: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.rid2sids.pkl
  path_snippets: data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz
  path_reviews: data/yelp_philadelphia/split-v1/reviews.parquet
validator:
  type: huggingface-nli
  mode: reranking
  min_entailment: 0.2
  model_name: ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli
  batch_size: 2000
scorer:
  type: RRF  # reciprocal rank fusion
  k: 60
```
</details>

## Configuration Fields (Baseline)

The structure is similar to SnipRec but without the query parser, expander and validator.

For document-based baseline, LlamaIndex is used for retrieval. See the example below.


### Example (Document-Based Baseline)

<details>
    <summary>`config/recommender/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml` (Click to expand)</summary>

```yaml
llm:
  type: openai
  model_name: gpt-4o-mini-2024-07-18
  params:
    temperature: 0
    max_tokens: 1024
    seed: 0
  system_message: "You are a Recommender chatting with a Seeker to provide restaurant recommendation. Your task is to ask questions for understanding the Seeker's preference."
  prompt: |-
    # Role-Play Task: Recommender
    You will play the role of a Recommender helping a Seeker find a restaurant that suits the Seeker's preferences.

    Based on the conversation log provided below, identify the most relevant aspect of the Seeker's preferences that will help refine the search for a suitable restaurant. Your question should focus only on one topic. Do not ask about multiple topics at once.

    **Dialogue Context:**
    {context}
    Recommender:

    Now, generate a response in the role of the Recommender.

    **Response Guidelines:**

    - Your response should be concise, typically one sentence. Avoid asking multiple questions at once.
    - Do not ask for a restaurant name or any personal or street names.
encoder:
  type: none
index:
  type: llama-index
  target: document
  hf_text_encoder_model_name: BAAI/bge-base-en-v1.5
  path_index: data/yelp_philadelphia/split-v1/llama-index/doc.item-v1.gpt-4o-mini.bge-base
  path_id2iids: data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.rid2iid.pkl
  path_iid2id: data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.iid2rid.pkl
  path_reviews: data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.parquet
  top_k: 100
scorer:
  type: RRF  # reciprocal rank fusion
  k: 60
```
</details>