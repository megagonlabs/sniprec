from collections import defaultdict
from concurrent.futures import as_completed
from concurrent.futures import ThreadPoolExecutor
import argparse
import ast
import gzip
import json
import os

from dotenv import find_dotenv
from dotenv import load_dotenv
from tqdm import tqdm
from openai import OpenAI
from openai.types.chat import ChatCompletion

PROMPT = """Convert Yelp attributes into short English sentences.

**Instructions**:
    - Translate a given Yelp attribute (key and value) into a simple sentence.
    - Retain the attribute's original expression where possible.

**Examples**:
    - ("Alcohol", "none") → `{{"key": "Alcohol", "value": "none", "sentence": "This place does not serve alcohol."}}`
    - ("BikeParking", "True") → `{{"key": "BikeParking", "value": "True", "sentence": "This place has bike parking."}}`
    - ("BusinessAcceptsCreditCards", "False") → `{{"key": "BusinessAcceptsCreditCards", "value": "False", "sentence": "This place does not accept credit cards."}}`
    - ("BusinessParking/street", "True") → `{{"key": "BusinessParking/street", "value": "True", "sentence": "This place has street parking."}}`
    - ("Ambience/touristy", "True") → `{{"key": "Ambience/touristy", "value": "True", "sentence": "This place has a touristy ambience."}}`

**Guidelines**:
    - The venue can be a restaurant, cafe, bar, shop, or any place offering services or products.
    - Note that not all attributes are for food/drink.
    - Your output should be formatted as `{{"key": <attribute key>, "value": <attribute value>, "sentence": <output sentence>}}`.

Now, convert the phrase: ("{key}", "{value}") into a sentence."""

PRICE = {
    "gpt-4.1-mini-2025-04-14": {
        "input": 0.400 / 1000000,
        "output": 1.600 / 1000000,
    },
    "gpt-4o-mini-2024-07-18": {
        "input": 0.150 / 1000000,
        "output": 0.600 / 1000000,
    },
}


def call_api(client: OpenAI, key: str, value: str) -> ChatCompletion:
    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant analyzing Yelp attributes.",
            },
            {"role": "user", "content": PROMPT.format(key=key, value=value)},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "yelp_attribute_response",
                "schema": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "The original Yelp attribute key",
                            "enum": [key],
                        },
                        "value": {
                            "type": "string",
                            "description": "The original Yelp attribute value",
                            "enum": [value],
                        },
                        "sentence": {
                            "type": "string",
                            "description": f"The verbalized sentence for the attribute: ({key}, {value})",
                        },
                    },
                    "required": ["key", "value", "sentence"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        },
        seed=0,
        temperature=0,
        max_tokens=512,
    )
    return response


def main(args):
    # Load the Yelp businesses file
    with gzip.open(args.path_item, "rt") as f:
        items = [json.loads(line) for line in f]
    print(f"Read {len(items)} items from {args.path_item}")

    # Extract unique key-value pairs from attributes
    attributes = defaultdict(int)  # (key, value) -> counts
    num_skip = 0
    for item in items:
        if "attributes" not in item or item["attributes"] is None:
            num_skip += 1
            continue
        assert isinstance(item["attributes"], dict)
        for key, value in item["attributes"].items():
            if value is not None and value.startswith("u'"):  # e.g. "u'no'"
                value = ast.literal_eval(value)
            if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
                for subkey, subvalue in ast.literal_eval(value).items():
                    attributes[(f"{key}/{subkey}", str(subvalue))] += 1
                continue
            value = str(value).strip("'")
            attributes[(key, value)] += 1
    print(f"Found {len(attributes)} unique attributes")
    print(f"Skipped {num_skip} items without attributes")

    _ = load_dotenv(find_dotenv(), override=True)
    openai_api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=openai_api_key)

    # Verbalize categories
    print(f"Verbalizing {len(attributes)} attributes with {args.num_workers} workers")
    attribute_info = defaultdict(dict)
    ## Process RestaurantsPriceRange2
    for (key, value), counts in sorted(attributes.items()):
        if key != "RestaurantsPriceRange2":
            continue
        sentence = {
            "1": "This place is in the price range of below $10.",
            "2": "This place is in the price range of $11 to $30.",
            "3": "This place is in the price range of $31 to $60.",
            "4": "This place is in the price range of above $61.",
            "None": "No price range information is available for this place.",
        }[value]
        attribute_info[key][value] = {
            "sentence": sentence,
            "counts": counts,
        }
    ## Process other attributes
    input_tokens, output_tokens = 0, 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {
            executor.submit(call_api, client, key, value): (key, value)
            for (key, value) in sorted(attributes.keys())
            if key != "RestaurantsPriceRange2"
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            response = future.result()
            output = json.loads(response.choices[0].message.content)
            key, value = output["key"], output["value"]
            counts = attributes[(key, value)]
            attribute_info[key][value] = {
                "sentence": output["sentence"],
                "counts": counts,
            }
            # Usage
            input_tokens += response.usage.prompt_tokens
            output_tokens += response.usage.completion_tokens

    # Show the cost
    input_cost, output_cost = (
        input_tokens * PRICE[args.model]["input"],
        output_tokens * PRICE[args.model]["output"],
    )
    print(f"Total input tokens: {input_tokens} - Cost: ${input_cost:.4f}"),
    print(f"Total output tokens: {output_tokens} - Cost: ${output_cost:.4f}"),
    print(f"Total cost: ${input_cost + output_cost:.4f}")

    # Output
    num_attributes = sum(len(v) for v in attribute_info.values())
    print(f"Saving {num_attributes} attributes ({len(attribute_info)} keys) to {args.path_output}")
    with open(args.path_output, "w") as f:
        json.dump(attribute_info, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verbalize Yelp venue attributes.")
    parser.add_argument(
        "-i",
        "--item",
        dest="path_item",
        default="data/yelp_philadelphia/items.filtered-v1.jsonl.gz",
        help="Path to the item file (.json.gz)",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=str,
        default="data/yelp_philadelphia/items.filtered-v1.categories-v1.json",
        help="Output file for verbalized Yelp categories",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="gpt-4.1-mini-2025-04-14",
        help="OpenAI model name",
    )
    parser.add_argument(
        "-w",
        "--num-workers",
        type=int,
        default=10,
        help="Number of concurrent workers for API calls",
    )
    args = parser.parse_args()

    main(args)
