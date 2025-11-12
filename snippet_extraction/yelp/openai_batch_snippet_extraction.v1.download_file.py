"""Download the output file from a completed batch processing job."""

from concurrent.futures import as_completed
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from typing import Tuple
import argparse
import gzip
import json
import uuid

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletion
from tqdm import tqdm
import pandas as pd

load_dotenv(override=True)
client = OpenAI()


PRICES = {
    "gpt-4.1-mini-2025-04-14": {"input": 0.2 / 1_000_000, "output": 0.8 / 1_000_000},
    "gpt-4o-mini-2024-07-18": {"input": 0.075 / 1_000_000, "output": 0.3 / 1_000_000},
}

parser = argparse.ArgumentParser()
parser.add_argument(
    "-b", "--batch-id", type=Path, nargs="+", default=None, help="Batch ID"
)
parser.add_argument(
    "-r",
    "--reviews",
    dest="path_reviews",
    type=Path,
    default="data/yelp_philadelphia/reviews.filtered-v1.parquet",
    help="Path to the original review data",
)
parser.add_argument(
    "-o",
    "--output",
    dest="path_output",
    type=Path,
    default="data/yelp_philadelphia/snippets.v1.jsonl.gz",
    help="Path to the output file",
)
parser.add_argument("--num-workers", type=int, default=10, help="Number of workers")
args = parser.parse_args()

batch_ids = args.batch_id

# Load the original review data
path_reviews = args.path_reviews
reviews = pd.read_parquet(path_reviews)
print(f"Loaded {len(reviews)} reviews from {path_reviews}")


def call_api(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    response_format: dict[str, Any],
    custom_id: str,
    seed: int = 0,
) -> Tuple[str, ChatCompletion]:
    """Calls the API to generate a completion based on the provided parameters."""
    return custom_id, client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        response_format=response_format,
        seed=seed,
    )


examples = []  # for sanity-check
snippets = []
num_empty = 0
num_errors = 0
input_tokens, input_cost = 0, 0
output_tokens, output_cost = 0, 0
for batch_id in batch_ids:
    batch_status = client.batches.retrieve(batch_id)
    # Download
    file_id = batch_status.output_file_id
    responses = []
    if file_id:
        print(f"Downloading {file_id=}")
        content = client.files.content(file_id)
        responses = [
            json.loads(line) for line in tqdm(content.iter_lines(), desc="Parsing")
        ]
    if batch_status.status == "expired":
        print(f"Batch processing expired ({batch_id}): {batch_status.status}")

        # There are missing data in the batch processing
        error_file_id = batch_status.error_file_id
        print(f"Downloading an error file: {error_file_id=}")
        content = client.files.content(error_file_id)
        error_log = [json.loads(line) for line in content.iter_lines()]
        print(f"{len(error_log)} missing data")
        custom_ids = set([log["custom_id"] for log in error_log])
        # Get input file
        input_file_id = batch_status.input_file_id
        print(f"Downloading an input file: {input_file_id=}")
        content = client.files.content(input_file_id)
        inputs = [json.loads(line) for line in content.iter_lines()]
        # Extract incomplete input data
        incomplete_inputs = [
            (input["custom_id"], input["body"])
            for input in inputs
            if input["custom_id"] in custom_ids
        ]
        print(f"Generating {len(incomplete_inputs)} missing data")
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = []
            for custom_id, input_data in incomplete_inputs:
                futures.append(
                    executor.submit(
                        call_api,
                        model=input_data["model"],
                        messages=input_data["messages"],
                        max_tokens=input_data["max_tokens"],
                        temperature=input_data["temperature"],
                        response_format=input_data["response_format"],
                        seed=input_data.get("seed", 0),
                        custom_id=custom_id,
                    )
                )
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Calling API"
            ):
                custom_id, response = future.result()
                responses.append(
                    {"custom_id": custom_id, "response": {"body": response.to_dict()}}
                )
    elif batch_status.status == "completed":
        pass
    else:
        print(f"Batch processing not completed ({batch_id}): {batch_status.status}")
        continue

    for i, response in enumerate(responses, start=1):
        review_id = response["custom_id"]
        try:
            result = json.loads(
                response["response"]["body"]["choices"][0]["message"]["content"]
            )
        except (json.JSONDecodeError, KeyError):
            # print(f"Failed to parse response for {review_id}")
            num_errors += 1
            continue
        review = reviews.loc[review_id]
        if i == 1:  # sanity-check
            print("# Review")
            print(review["text"] + "\n")
            print("# Propositions")
            for proposition in result["propositions"]:
                print("- " + proposition["sentence"])
            print("-" * 80)

        """ if i <= 100:  # take the first 100 examples from each batch for sanity check
            examples.append(
                {
                    "review_id": review_id,
                    "review": review["text"],
                    "propositions": "\n".join(
                        p["sentence"] for p in result["propositions"]
                    ),
                }
            ) """
        for proposition in result["propositions"]:
            sentence = proposition["sentence"].strip()
            if len(sentence) == 0:
                num_empty += 1
                continue
            snippet_id = str(uuid.uuid4())
            snippets.append(
                {
                    "id": snippet_id,
                    "review_id": review_id,
                    "item_id": review["item_id"],
                    "user_id": review["user_id"],
                    "prop": {
                        "Proposition": sentence,
                    },
                }
            )
        # Usage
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

print(f"Number of snippets: {len(snippets)} (empty: {num_empty}, errors: {num_errors})")

# Show usage
print("Usage:")
print(f"Input: {input_tokens} (${input_cost:.2f})")
print(f"Output: {output_tokens} (${output_cost:.2f})")

path_output = args.path_output
print(f"Write {len(snippets)} to {path_output}")
with gzip.open(path_output, "wt") as f:
    for snippet in snippets:
        f.write(json.dumps(snippet) + "\n")
