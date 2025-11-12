"""Use OpenAI API to summarize top reviews for each item on Amazon."""

from collections import defaultdict
from concurrent.futures import as_completed
from concurrent.futures import ProcessPoolExecutor
from pprint import pprint
import argparse
import ast
import gzip
import json

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
import tiktoken

# OpenAI parameters
PRICING = {
    "gpt-4.1-mini-2025-04-14": 0.20 / 1_000_000,
    "gpt-4o-2024-11-20": 1.25 / 1_000_000,
    "gpt-4o-mini-2024-07-18": 0.07 / 1_000_000,
}
MAX_NUM_REQUESTS = 25_000  # 50_000

parser = argparse.ArgumentParser()
parser.add_argument(
    "--reviews",
    dest="path_reviews",
    type=str,
    default="reviews.filtered-v1.jsonl.gz",
    help="Review data file (.jsonl.gz)",
)
parser.add_argument(
    "--items",
    dest="path_items",
    type=str,
    default="items.filtered-v1.jsonl.gz",
    help="Item data file (.jsonl.gz)",
)
parser.add_argument(
    "-m",
    "--model",
    dest="openai_model",
    type=str,
    default="gpt-4.1-mini-2025-04-14",
    choices=list(PRICING.keys()),
    help="OpenAI model",
)
parser.add_argument(
    "-o", "--output", dest="path_output", type=str, required=True, help="Output file"
)
parser.add_argument(
    "-n",
    type=int,
    default=5,
    help="Number of reviews per rating polarity per restaurant. Default is 5, meaning we use 5 positive and 5 negative reviews.",
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Only estimate the cost without sending the requests",
)
parser.add_argument("-j", "--jobs", type=int, default=1, help="Number of parallel jobs")
args = parser.parse_args()

# Set your OPENAI_API_KEY in the environment variables
load_dotenv(override=True)
client = OpenAI()

# Read the review data
reviews = {}
iid2rid = defaultdict(list)  # item ID to review ID
with gzip.open(args.path_reviews, "rt") as f:
    for line in tqdm(f, desc="Reading reviews"):
        data = json.loads(line)
        iid = data["item_id"]
        rid = data["id"]
        reviews[rid] = data
        iid2rid[iid].append(rid)
print(f"Read {len(reviews)} reviews from {args.path_reviews}")
items = {}
with gzip.open(args.path_items, "rt") as f:
    for line in tqdm(f, desc="Reading item metadata"):
        data = json.loads(line)
        iid = data["item_id"]
        items[iid] = data
print(f"Read {len(items)} items from {args.path_items}")

PROMPT_TEMPLATE = """Given some popular reviews about a restaurant named "{item_name}", identify and summarize what people liked and disliked about it. Focus on common opinions and summarize them into up to five sentences for each category, under `likes` and `dislikes` respectively. If there are no specific likes or dislikes mentioned, simply write "None" under the corresponding tag.

Here are some basic information about the restaurant and reviews about it:
----
{item_info}
----

Reviews:
{reviews}


Now, summarize the likes and dislikes using the following JSON format:
```json
{{"likes": "[sentences or None]", "dislikes": "[sentences or None]"}}
```"""


# Cost estimate
if args.openai_model.startswith("gpt-4.1"):
    encoding = tiktoken.get_encoding("o200k_base")
else:
    encoding = tiktoken.encoding_for_model(args.openai_model)
requests = []
num_tokens = 0
num_skipped = 0


# Define a function to handle query preparation for a single item
def prepare_request(batch_item_rids):
    batch_requests = []
    for item, rids in batch_item_rids:
        item_id = item["item_id"]
        item_name = item["name"]
        assert item_name is not None

        # Get item information
        info = {}
        info["Categories"] = item["categories"]
        if isinstance(item.get("attributes"), dict):
            for key, value in item["attributes"].items():
                if key in {"BusinessAcceptsCreditCards", "RestaurantsPriceRange2"}:
                    continue
                if value is None or value.lower() == "none":
                    continue
                if value.startswith("u'"):
                    value = ast.literal_eval(value)
                if value.startswith("{") and value.endswith("}"):
                    for subkey, value in ast.literal_eval(value).items():
                        pass
                        # info[f"{key}/{subkey}"] = value
                    continue
                if value == "True":
                    value = "Yes"
                elif value == "False":
                    value = "No"
                info[key] = value
        item_info = "\n\n".join(
            [
                f"{key}:\n{value}"
                for key, value in info.items()
                if len(value.strip()) > 0
            ]
        )

        _reviews = sorted(
            [reviews[rid] for rid in rids],
            key=lambda x: x.get("helpful_vote", 0),
            reverse=True,
        )
        if (
            len(_reviews) == 0
        ):  # no review --> This restaurant will not be used for evaluation. Skip.
            continue
        if len(_reviews) < args.n * 2:
            pass
            # return None

        positive_reviews, negative_reviews = [], []
        for review in _reviews:
            if len(positive_reviews) < args.n and review["stars"] >= 4:  # positive
                positive_reviews.append(review)
            if len(negative_reviews) < args.n and review["stars"] <= 2:  # negative
                negative_reviews.append(review)
            if len(positive_reviews) >= args.n and len(negative_reviews) >= args.n:
                break
        review_texts = []

        for i in range(args.n):
            if i < len(positive_reviews):
                review_texts.append(
                    f"**{len(review_texts)+1}**\n----\n{positive_reviews[i]['text']}\n----"
                )
            if i < len(negative_reviews):
                review_texts.append(
                    f"**{len(review_texts)+1}**\n----\n{negative_reviews[i]['text']}\n----"
                )
        review_texts = "\n\n".join(review_texts)

        prompt = PROMPT_TEMPLATE.format(
            item_name=item_name,
            item_info=item_info,
            reviews=review_texts,
        )

        messages = [
            {"role": "system", "content": "You are a helpful assistant. No prose."},
            {"role": "user", "content": prompt},
        ]

        request = {
            "custom_id": item_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": args.openai_model,
                "messages": messages,
                "max_tokens": 4000,
                "temperature": 1.0,
                "seed": 0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "summary_response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "likes": {
                                    "type": "string",
                                    "description": "A summary of the aspects that customers appreciated in the reviews.",
                                },
                                "dislikes": {
                                    "type": "string",
                                    "description": "A summary of the aspects that customers found unsatisfactory in the reviews.",
                                },
                            },
                            "required": ["likes", "dislikes"],
                            "additionalProperties": False,
                        },
                        "strict": True,
                    },
                },
            },
        }
        batch_requests.append(request)
    return batch_requests


num_workers = args.jobs
BATCH_SIZE = 1000
process_input = [(items[iid], rids) for iid, rids in iid2rid.items() if iid in items]
print(
    f"Processing {len(process_input)}/{len(iid2rid)} items with {num_workers} workers"
)
batches = [
    process_input[i : i + BATCH_SIZE] for i in range(0, len(process_input), BATCH_SIZE)
]
requests = []
with ProcessPoolExecutor(max_workers=num_workers) as executor:
    futures = {executor.submit(prepare_request, batch): batch for batch in batches}
    for future in tqdm(as_completed(futures), total=len(batches), desc="Processing requests"):
        requests += future.result()

# Drop None values
N = len(requests)
requests = [req for req in requests if req is not None]
num_skipped = N - len(requests)

# Write results and print cost estimate
num_tokens = sum(
    len(encoding.encode(req["body"]["messages"][1]["content"])) for req in requests
)

print(f"Skipped {num_skipped} items")
print(f"Total number of tokens: {num_tokens}")
print(f"Estimated cost (input): ${num_tokens * PRICING[args.openai_model]:.4f}")

# Stop here if you only want to estimate the cost
if args.dry_run:
    exit()

print(f"Write {len(requests)} requests to {args.path_output}")

# Create and send batch files
batches = [
    requests[i : i + MAX_NUM_REQUESTS]
    for i in range(0, len(requests), MAX_NUM_REQUESTS)
]

for i, batch in enumerate(batches):
    path_output = f"{args.path_output}.batch{i}.jsonl"
    print(f"Writing {len(batch)} requests to {path_output}")
    with open(path_output, "w") as f:
        f.write("\n".join(json.dumps(request) for request in batch) + "\n")

    batch_input_file = client.files.create(
        file=open(path_output, "rb"), purpose="batch"
    )

    batch_input_file_id = batch_input_file.id

    ret = client.batches.create(
        input_file_id=batch_input_file_id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": f"summarize reviews: {args.path_reviews}"},
    )
    pprint(ret)
