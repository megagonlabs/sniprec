from collections import defaultdict
from concurrent.futures import as_completed
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import json
import os

from dotenv import find_dotenv
from dotenv import load_dotenv
from tqdm import tqdm
from openai import OpenAI
from openai.types.chat import ChatCompletion

PROMPT = """Convert Amazon categories into short English sentences.

**Instructions**:
    - Translate a given Amazon category into a simple sentence.
    - Do not modify the given phrase except for capitalization.

**Examples**:
    - "Books > Arts & Photography" → `{{"category": "Books > Arts & Photography", "sentence": "The book is categorized under Arts & Photography."}}`
    - "Audible Books & Originals > Children's Audiobooks > Animals & Nature > Animals > Rabbits" → `{{"category": "Audible Books & Originals > Children's Audiobooks > Animals & Nature > Animals > Rabbits", "sentence": "The audiobook is categorized under Children's Audiobooks, focusing on Animals & Nature, specifically about Rabbits."}}`
    - "Books > Business & Money > Investing" → `{{"category": "Books > Business & Money > Investing", "sentence": "The book is categorized under Business & Money with a focus on Investing."}}`
    - "Books > Politics & Social Sciences > Politics & Government" → `{{"category": "Books > Politics & Social Sciences > Politics & Government", "sentence": "The book is about politics and government within the politics and social sciences category."}}`
    - "Books > Science Fiction & Fantasy > Fantasy" → `{{"category": "Books > Science Fiction & Fantasy > Fantasy", "sentence": "The book is categorized under Science Fiction & Fantasy, specifically focusing on Fantasy."}}`

**Guidelines**:
    - Capitalization is allowed; other modifications to the phrase are not.
    - The product can be a book, audiobook, or any item available on Amazon.
    - Note that not all categories are for books.
    - Your output should be formatted as `{{"category": <input category>, "sentence": <output sentence>}}`.

Now, convert the phrase: "{category}" into a sentence."""

PRICE = {
    "gpt-4o-mini-2024-07-18": {
        "input": 0.150 / 1000000,
        "output": 0.600 / 1000000,
    },
    "gpt-4.1-mini-2025-04-14": {
        "input": 0.400 / 1000000,
        "output": 1.600 / 1000000,
    },
}


def call_api(client: OpenAI, category: str) -> ChatCompletion:
    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant analyzing Amazon categories.",
            },
            {"role": "user", "content": PROMPT.format(category=category)},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "amazon_category_response",
                "schema": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "description": "The original Amazon category",
                            "enum": [category],
                        },
                        "sentence": {
                            "type": "string",
                            "description": f"The verbalized sentence for the category: {category}",
                        },
                    },
                    "required": ["category", "sentence"],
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
    # Load the Amazon item file (metadata)
    with gzip.open(args.path_item, "rt") as f:
        items = [json.loads(line) for line in f]
    print(f"Read {len(items)} items from {args.path_item}")

    # Extract unique categories
    categories = defaultdict(int)  # counter
    num_skip = 0
    for item in items:
        if not isinstance(item["categories"], list) or len(item["categories"]) == 0:
            num_skip += 1
            continue
        category = " > ".join(c.strip() for c in item["categories"])
        categories[category] += 1
    print(f"Found {len(categories)} unique categories")

    # Initialize OpenAI client
    _ = load_dotenv(find_dotenv(), override=True)
    openai_api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=openai_api_key)

    # Verbalize categories
    print(f"Verbalizing {len(categories)} categories with {args.num_workers} workers")
    category_info = {}
    input_tokens, output_tokens = 0, 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {
            executor.submit(call_api, client, category): category
            for category in sorted(categories.keys())
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            response = future.result()
            output = json.loads(response.choices[0].message.content)
            category = output["category"]
            counts = categories[category]
            category_info[category] = {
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
    print(f"Saving {len(category_info)} categories to {args.path_output}")
    with open(args.path_output, "w") as f:
        json.dump(category_info, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verbalize Amazon categories.")
    parser.add_argument(
        "-i",
        "--item",
        dest="path_item",
        default="data/amazon_books/items.filtered-v1.jsonl.gz",
        help="Path to the item file (.json.gz)",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=str,
        default="data/amazon_books/items.filtered-v1.categories-v1.json",
        help="Output file for verbalized Amazon categories",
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
