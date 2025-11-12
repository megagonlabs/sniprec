"""Download the output file from a completed batch processing job.

This script will generate a result in the following format:
{"review_id": "review_1", "category": "category_1"}
{"review_id": "review_2", "category": "category_2"}
...
"""

import argparse
import json

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


load_dotenv(override=True)
client = OpenAI()

PRICES = {
    "gpt-4.1-mini-2025-04-14": {"input": 0.2 / 1_000_000, "output": 0.8 / 1_000_000},
    "gpt-4o-mini-2024-07-18": {"input": 0.07 / 1_000_000, "output": 0.3 / 1_000_000},
}
parser = argparse.ArgumentParser(
    description="Download the output file from a completed batch processing job."
)
parser.add_argument("--batch-ids", nargs="+", required=True, help="Batch IDs")
parser.add_argument(
    "-o",
    "--output",
    dest="path_output",
    type=str,
    required=True,
    default="data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.category.gpt-4p1-mini.v1.jsonl",
    help="Output file",
)
args = parser.parse_args()

batch_ids = args.batch_ids
print(f"Downloading {len(batch_ids)} batch(es)")

categories = []  # [{"review_id": str, "category": str}]
input_tokens, input_cost = 0, 0
output_tokens, output_cost = 0, 0
for batch_id in batch_ids:
    batch_status = client.batches.retrieve(batch_id)
    if batch_status.status != "completed":
        print(f"Batch processing not completed ({batch_id}): {batch_status.status}")
        continue
    file_id = batch_status.output_file_id

    # Download
    print(f"Downloading file_id={file_id}")
    content = client.files.content(file_id)
    responses = [
        json.loads(line) for line in tqdm(content.iter_lines(), desc="Parsing")
    ]

    for response in responses:
        input_tokens += response["response"]["body"]["usage"]["prompt_tokens"]
        input_cost += (
            response["response"]["body"]["usage"]["prompt_tokens"]
            * PRICES[response["response"]["body"]["model"]]["input"]
        )
        output_tokens += response["response"]["body"]["usage"]["completion_tokens"]
        output_cost += (
            response["response"]["body"]["usage"]["completion_tokens"]
            * PRICES[response["response"]["body"]["model"]]["output"]
        )
        review_id = response["custom_id"]
        result = json.loads(
            response["response"]["body"]["choices"][0]["message"]["content"]
        )

        categories.append(
            {"review_id": review_id, "category": result.get("yelp_category", "")}
        )

# Show usage
print("Usage:")
print(f"Input: {input_tokens} (${input_cost:.2f})")
print(f"Output: {output_tokens} (${output_cost:.2f})")

path_output = args.path_output
print(f"Write {len(categories)} to {path_output}")
with open(path_output, "w") as f:
    for category in categories:
        f.write(json.dumps(category) + "\n")
