"""OpenAI-powered User Simulator for Conversational Recommender Systems.

This module implements a user simulator that mimics real users in conversational
recommendation scenarios. The simulator is based on actual user reviews and uses
Large Language Models to generate realistic user responses during conversations
with recommender systems.

Key Features:
- Role-playing based on real user reviews and item preferences
- Configurable item information presentation (with/without attributes)
- Support for multiple datasets (Yelp restaurants, Amazon books/clothing)
- LLM-based response generation with customizable prompts
- Token usage tracking for cost monitoring

The simulator is used for:
1. Evaluating recommender system performance in controlled settings
2. Comparing different recommendation approaches with identical user behavior
3. Generating reproducible experimental results

Usage:
    simulator = OpenAIUserSimulator(config)
    simulator.start_new_session(simulation_seed)
    response = simulator.respond(conversation_messages)
"""
from string import Formatter
from typing import Any, Optional
import ast
import json

import pandas as pd

from utils import call_openai_api


def format_messages(messages: list[dict[str, str]]) -> str:
    """Convert dialog history from dictionary format to string format.

    This function transforms a conversation history from the API message format
    (list of role-content dictionaries) into a human-readable string format
    suitable for prompt construction.

    Args:
        messages: Dialog history where each turn contains 'role' and 'content' keys.
                 Roles are typically 'recommender' and 'seeker'.

    Returns:
        str: Formatted conversation string with each turn on a new line
             in the format "Role: content".

    Example:
        Input: [{"role": "recommender", "content": "Hello!"},
                {"role": "seeker", "content": "Hi there!"}]
        Output: "Recommender: Hello!\nSeeker: Hi there!"
    """
    context = []
    for turn in messages:
        role = turn["role"].capitalize()
        content = turn["content"]
        context.append(f"{role}: {content}")
    return "\n".join(context)


def get_item_info(
    item_info: dict[str, Any],
    use_attributes: bool = True,
    key_category: Optional[str] = None,
) -> str:
    """Convert item information dictionary to formatted string for simulator prompts.

    This function processes item metadata from different datasets (Yelp, Amazon)
    and formats it into a consistent string representation. It handles dataset-specific
    attribute formats and provides human-readable descriptions.

    Args:
        item_info: Dictionary containing item metadata (categories, attributes, etc.)
        use_attributes: Whether to include detailed attributes in the output.
                        Set to False for attribute-free experiments.
        key_category: Optional specific category to use instead of full category list.
                      Useful for simplifying category information.

    Returns:
        str: Formatted item information string with each attribute on a new line
             in the format "- key: value".

    Note:
        - Handles Yelp-specific attributes (price ranges, boolean values)
        - Processes Amazon-specific fields (author, features, description, price)
        - Converts nested JSON structures to readable format
        - Standardizes boolean values to Yes/No format
    """
    info = {}

    # Handle category information
    if key_category is not None:
        info["Category"] = key_category
    else:
        info["Categories"] = item_info["categories"]

    if use_attributes:
        # Process Yelp restaurant attributes
        if isinstance(item_info.get("attributes"), dict):
            for key, value in item_info["attributes"].items():
                if value is None:
                    continue

                # Convert Yelp price range codes to readable format
                if key == "RestaurantsPriceRange2":
                    key = "Price Range"
                    value = {
                        "1": "Below $10",
                        "2": "$11-$30",
                        "3": "$31-$60",
                        "4": "Above $61",
                    }[value]

                # Handle unicode string literals
                if value.startswith("u'"):
                    value = ast.literal_eval(value)

                # Process nested JSON attributes
                if value.startswith("{") and value.endswith("}"):
                    for subkey, subvalue in ast.literal_eval(value).items():
                        info[f"{key}/{subkey}"] = subvalue
                    continue

                # Standardize boolean values
                if value == "True":
                    value = "Yes"
                elif value == "False":
                    value = "No"

                info[key] = value

        # Process Amazon item attributes (books, clothing, etc.)
        if "item_id" in item_info:
            try:
                info["Author"] = item_info["author"]["name"]
            except:
                pass
            try:
                info["Features"] = " ".join(item_info.get("features", [])).strip()
            except:
                pass
            try:
                info["Description"] = "\n    ".join(item_info.get("description", [])).strip()
            except:
                pass
            try:
                info["Price"] = "$" + str(item_info["price"])
            except:
                pass

    return "\n".join([f"- {key}: {value}" for key, value in info.items()])


class OpenAIUserSimulator:
    """OpenAI-powered user simulator for conversational recommendation experiments.

    This class simulates a user in a conversational recommendation scenario by
    role-playing based on real user reviews and item information. It uses OpenAI's
    language models to generate contextually appropriate responses that reflect
    the preferences and opinions expressed in the source review.

    The simulator maintains session state including user preferences, item information,
    and conversation context. It can be configured to use different levels of item
    detail and to include or exclude certain types of information.

    Attributes:
        config: Configuration dictionary containing LLM settings and item info options
        user_id: ID of the user being simulated
        item_id: ID of the preferred item for this simulation session
        item_info: Detailed information about the preferred item
        review_text: The user's review text that serves as the basis for simulation
        item_info_str: Formatted string representation of item information
        item_review_summary_str: Formatted string of review summaries for the item
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize the user simulator with configuration settings.

        Args:
            config: Configuration dictionary containing:
                - llm: LLM configuration (model, prompts, parameters)
                - item_info: Settings for item information presentation
        """
        self.config = config

        # Session state variables - initialized per session
        self.user_id: Optional[str] = None  # ID of the user being simulated
        self.item_id: Optional[str] = None  # ID of the positive item
        self.item_info: Optional[dict[str, Any]] = None  # Information about the positive item
        self.key_item_category: Optional[str] = None  # Category of the positive item
        self.review_id: Optional[str] = None  # ID of the user's review of the positive item
        self.review_text: Optional[str] = None  # Review text of the positive item

        # Formatted strings for prompt construction
        self.item_info_str: str = ""
        self.item_review_summary_str: str = ""

        # Set up OpenAI API configuration
        assert "llm" in config, "LLM configuration is required"
        llm_config = config["llm"]
        assert llm_config.get("type") == "openai", "Only OpenAI LLM type is supported"

        self.openai_model_name = llm_config["model_name"]
        self.system_message = llm_config["system_message"]
        self.response_prompt = llm_config["prompt"]
        self.openai_params = llm_config.get("params", {})
        self.openai_usage: dict[str, dict[str, int]] = {}

        # Load review summaries for enhanced item information
        self.all_review_summaries: dict[str, dict[str, Any]] = {}
        try:
            summary_path = config["item_info"]["path_summary"]
            with open(summary_path) as f:
                for line in f:
                    summary_data = json.loads(line)
                    item_id = summary_data["item_id"]
                    self.all_review_summaries[item_id] = summary_data
        except (KeyError, FileNotFoundError):
            raise ValueError("Valid path_summary is required in item_info config")

        # Item information presentation settings
        self.use_attributes = config["item_info"].get("use_attributes", False)
        self.include_negative_summary = config["item_info"].get(
            "include_negative_summary", False
        )

    def start_new_session(self, seed: dict[str, Any]) -> None:
        """Initialize a new simulation session with the given seed data.

        This method sets up the simulator state for a new conversation based on
        a simulation seed that contains user information, item details, and the
        user's review. The seed data determines what the user will be looking for
        and how they will respond during the conversation.

        Args:
            seed: Simulation seed containing:
                - user_id: ID of the user to simulate
                - business_id/item_id: ID of the preferred item
                - review: Dictionary with user's review text and metadata
                - item: Item information (categories, attributes, etc.)
        """
        self.user_id = seed["user_id"]
        self.item_id = seed["item_id"]

        self.review_id = seed["review_id"]
        self.review_text = seed["review"]["text"]

        # Extract item information
        self.item_info = seed["item"]

        # Handle category information for prompt construction
        self.key_item_category = None
        if "category" in seed:
            if isinstance(seed["category"], list):
                self.key_item_category = (
                    "n/a" if len(seed["category"]) == 0
                    else " > ".join(seed["category"])
                )
            else:
                self.key_item_category = seed["category"]

        # Format item information for use in prompts
        if self.item_info is not None:
            self.item_info_str = get_item_info(
                self.item_info,
                use_attributes=self.use_attributes,
                key_category=self.key_item_category,
            )

        # Load and format review summaries if available
        self.item_review_summary_str = ""
        if len(self.all_review_summaries) > 0 and self.item_id is not None:
            self.item_review_summary = self.all_review_summaries.get(self.item_id, {})
            if "likes" in self.item_review_summary:
                self.item_review_summary_str = (
                    f"- What people generally like: {self.item_review_summary['likes']}"
                )
                if self.include_negative_summary and "dislikes" in self.item_review_summary:
                    self.item_review_summary_str += (
                        f"\n- What people generally don't like: {self.item_review_summary['dislikes']}"
                    )

    def respond(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Generate a user response based on conversation history and user preferences.

        This method generates contextually appropriate responses that reflect the
        user's preferences based on their review and the item they're looking for.
        It uses the configured LLM to generate responses that maintain consistency
        with the user's stated preferences.

        Args:
            messages: Conversation history as list of message dictionaries.
                     Each message has 'role' and 'content' keys.

        Returns:
            Dictionary containing:
                - message: Generated user response text
                - num_input_tokens: Number of input tokens used
                - num_output_tokens: Number of output tokens generated
        """
        # Extract parameters for prompt formatting using the response template
        params = {}
        for parsed_item in Formatter().parse(self.response_prompt):
            if parsed_item[1] is None:  # No placeholder key found
                continue
            key = parsed_item[1]

            # Fill in the appropriate values for each prompt placeholder
            if key == "item_info":
                params[key] = self.item_info_str
            elif key == "item_review_summary":
                params[key] = self.item_review_summary_str
            elif key == "review_text":
                params[key] = self.review_text or ""
            elif key == "context":
                params[key] = format_messages(messages)

        # Generate the complete prompt for the user simulator
        prompt = self.response_prompt.format(**params)

        # Construct messages for OpenAI API call
        api_messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt},
        ]

        # Generate response using OpenAI API
        response = call_openai_api(
            api_messages, self.openai_model_name, **self.openai_params
        )

        # Track API usage for cost monitoring
        if response.model_name not in self.openai_usage:
            self.openai_usage[response.model_name] = {
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }
        self.openai_usage[response.model_name][
            "num_input_tokens"
        ] += response.num_input_tokens
        self.openai_usage[response.model_name][
            "num_output_tokens"
        ] += response.num_output_tokens

        # print("User:", response.content)  # sanity check
        return {
            "message": response.content,
            "num_input_tokens": response.num_input_tokens,
            "num_output_tokens": response.num_output_tokens,
        }


TEST_PROMPT="""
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
""".strip()

if __name__ == "__main__":
    # Sanity check example run for the OpenAI user simulator.
    # This demonstrates loading data, creating a simulation seed, initializing the simulator,
    # and generating responses to sample conversation messages.
    import dotenv
    dotenv.load_dotenv(override=True)

    # Load and merge review and item data for Yelp Philadelphia dataset
    # Note: Merging on "item_id" as reviews and items contain "item_id"
    reviews = pd.read_parquet("data/yelp_philadelphia/reviews.filtered-v1.parquet")
    items = pd.read_parquet("data/yelp_philadelphia/items.filtered-v1.parquet")
    review_data = pd.merge(
        reviews,
        items,
        on="item_id",
        suffixes=("", "_item"),
        how="left",
    )

    # Pick the first row for a simple example seed
    row = review_data.iloc[0]
    seed = {
        "user_id": row["user_id"],
        "item_id": row["item_id"],
        "review_id": row["id"],
        "review": {"text": row["text"]},
        "item": {col: row[col] for col in items.columns if col != "item_id"},
        "category": row.get("categories", None),  # Optional category info
    }

    # Show the item info for reference
    print("Target Item Info:\n", get_item_info(seed["item"], use_attributes=True, key_category=seed["category"]))
    print("-" * 100 + "\n")

    # Show the review text for reference
    print("Review Text:\n", seed["review"]["text"])
    print("-" * 100 + "\n")

    # Define a sample config (mirroring structure from run_baseline_experiments.py)
    config = {
        "llm": {
            "type": "openai",
            "model_name": "gpt-4o-mini-2024-07-18",
            "params": {
                "temperature": 0,
                "max_tokens": 1024,
                "seed": 0,
            },
            "system_message": (
                "You are a Seeker who is looking for a restaurant recommendation. "
                "No prose, be concise and casual in the conversation."
            ),
            "prompt": TEST_PROMPT,
        },
        "item_info": {
            "use_attributes": True,  # Enable attributes in item info
            "path_summary": "data/yelp_philadelphia/gpt-4o-mini.summaries.5revs-5sents.v1.anonymized.gpt-4o-mini.jsonl",
            "include_negative_summary": False,  # Disable negative summaries
        }
    }

    # Initialize and start the simulator session
    user_simulator = OpenAIUserSimulator(config)
    user_simulator.start_new_session(seed)

    # First example: Respond to initial conversation messages
    messages_1 = [
        {"role": "recommender", "content": "Hi, how are you doing today?"},
        {"role": "seeker", "content": "Hey, I'm looking for good food and drink in Philadelphia. Do you have any recommendations for places I should check out?"},
        {"role": "recommender", "content": "Of course! What kind of cuisine are you in the mood for?"},
    ]
    response_1 = user_simulator.respond(messages_1)
    print("User Response 1:", response_1["message"])
    print("Input Tokens:", response_1["num_input_tokens"])
    print("Output Tokens:", response_1["num_output_tokens"])
    print("-" * 100 + "\n")

    # Second example: Respond to extended conversation messages
    messages_2 = [
        {"role": "recommender", "content": "Hi, how are you doing today?"},
        {"role": "seeker", "content": "Hey, I'm looking for good food and drink in Philadelphia. Do you have any recommendations for places I should check out?"},
        {"role": "recommender", "content": "Of course! What kind of cuisine are you in the mood for?"},
        {"role": "seeker", "content": "I'm in the mood for bagels and something casual."},
        {"role": "recommender", "content": "OK. What about Reading Terminal Market? It has great bagels, and you can also find many other foods and drinks there."},
    ]
    response_2 = user_simulator.respond(messages_2)
    print("User Response 2:", response_2["message"])
    print("Input Tokens:", response_2["num_input_tokens"])
    print("Output Tokens:", response_2["num_output_tokens"])
    print("-" * 100 + "\n")