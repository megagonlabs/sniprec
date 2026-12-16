# User Simulator Configurations

This directory contains YAML configuration files for user simulators used in the experiments.

## Configuration Fields

- `llm`: LLM configuration for the user simulator
  - `type`: LLM provider ("openai" or "fireworks")
  - `model_name`: Specific model version (e.g., gpt-4o-mini-2024-07-18)
  - `params`: Model parameters (temperature, max_tokens, seed)
  - `system_message`: System prompt for the user simulator role
  - `prompt`: Main prompt template with item information and conversation context
- `item_info`: Configuration for item information provided to the simulator
  - `use_attributes`: Whether to use item attributes in simulation (default: true)
  - `path_summary`: Path to item summary file (JSONL)
  - `include_negative_summary`: Whether to include negative aspects in summaries (default: false)

### Example

<details>
  <summary>`config/user_simulator/yelp_philadelphia/gpt-4o-mini.yaml` (Click to expand)</summary>

```yaml
# User simulator for Yelp Philadelphia (GPT-4o mini)
llm:
  type: openai
  model_name: gpt-4o-mini-2024-07-18
  params:
    temperature: 0
    max_tokens: 1024
    seed: 0
  system_message: "You are a Seeker who is looking for a restaurant recommendation. No prose, be concise and casual in the conversation."
  prompt: |-
    # Role-Play Task: Seeker
    You will play the role of a Seeker looking for a restaurant recommendation. You will interact with a Recommender to find a restaurant that suits your preferences.

    **Instructions:**

    - The Recommender will ask for your preferences to identify a restaurant that aligns with your tastes. Your role is to provide responses as hints based on the details below.
    - Express your preferences by answering the Recommender's questions based on the information provided below.

    **Details of Your Favorite Restaurant:**

    {item_info}
    {item_review_summary}

    **Your Opinion About It:**

    ```
    {review_text}
    ```

    **Dialogue Context:**

    {context}
    Seeker:

    Now, generate a response in the role of the Seeker based on the information provided above.

    **Response Guidelines:**

    - Your response should be concise, typically one sentence. Avoid giving multiple preference details at once.
    - If the data provided lacks specifics to answer the Recommender, communicate no particular preference. Try not to invent details.
    - Tailor your responses around `Your Opinion About It` rather than `Details of Your Favorite Restaurant` when there is conflicting information.
    - Keep your answers limited to the question asked.
    - Do not reveal the name of your favorite restaurant or any personal or street names.
    - Focus on answering the Recommender's questions. Do not proactively ask questions such as, "What kinds of restaurants are there?" or "Can you tell me about different cuisines in the area?"
item_info:
  use_attributes: true
  path_summary: data/yelp_philadelphia/gpt-4o-mini.summaries.5revs-5sents.anonymized.gpt-4o-mini.jsonl
  include_negative_summary: false
```
</details>