"""Use OpenAI API to identify key category of a restaurant based on a review."""

from pprint import pprint
import argparse
import gzip
import json

from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import over
from tqdm import tqdm
import pandas as pd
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
    "-r",
    "--reviews",
    dest="path_reviews",
    type=str,
    default="data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.parquet",
    help="Review data file (.jsonl.gz)",
)

parser.add_argument(
    "-i",
    "--items",
    dest="path_items",
    type=str,
    default="data/yelp_philadelphia/items.filtered-v1.jsonl.gz",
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
    "-o",
    "--output",
    dest="path_output",
    type=str,
    required=True,
    default="data/yelp_philadelphia/review_category/gpt-4p1-mini.review-categories",
    help="Output file",
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Estimate the cost without sending requests",
)
parser.add_argument("-j", "--jobs", type=int, default=1, help="Number of parallel jobs")
args = parser.parse_args()

# Set your OPENAI_API_KEY in the environment variables
load_dotenv(override=True)
client = OpenAI()

# Read the review data
df = pd.read_parquet(args.path_reviews)
print(f"Read {len(df)} reviews from {args.path_reviews}")

# Read the item data and merge with the review data (key=business_id)
items = {}  # item_id -> item
with gzip.open(args.path_items, "rt") as f:
    for line in f:
        item = json.loads(line)
        items[item["item_id"]] = item

df["categories"] = df["item_id"].map(
    lambda x: items[x]["categories"] if x in items else []
)
df["item_name"] = df["item_id"].map(lambda x: items[x]["name"] if x in items else "n/a")

PROMPT_TEMPLATE = """Your task is to identify the primary category that best matches the user's main interest based on a restaurant review.

**You will receive:**
- Review Information: A user’s review of their experience at the restaurant.
- Restaurant Information: The restaurant's name and a list of categories like cuisine types and meal settings. Some information will be relevant to the user’s preferences, but most will not.

**Your task:**
Determine the key category that aligns with the user's top interest.

**Example 1:**

User review:
```
I enjoyed pasta with my girlfriend. I went there by car but it was relatively easy to find a parking spot in the evening. It seems they allow BYOD, so I'd try it next time.
```

Restaurant:
- Name: Gastro 444
- Category: italian, breakfast, cafe, or dinner

Output:
seafood


**Example 2:**

Uesr review:
```
The sushi was fresh, and the chef even made a special roll for us. The atmosphere was serene, perfect for a quiet evening. I'm definitely coming back for more sashimi!
```

Restaurant:
- Name: Sushi Delight
- Category: japanese, seafood, bar, or lunch

Output:
japanese


**Example 3:**

Uesr review:
```
I stopped by for a quick bite during my lunch break. The sandwiches were decent, but the coffee was the highlight. I wish they had more seating options, though.
```

Restaurant:
- Name: Quick Eats
- Category: american, sandwiches, breakfast, or cafe

Output:
cafe


**Example 4:**

User review:
```
I had an amazing time with friends last night. The wine selection was impressive, and the staff was very knowledgeable about the different varieties. We spent hours just enjoying different wines and chatting. This place is definitely my new go-to for a relaxed evening out.
```

Restaurant:
- Name: Vino Haven
- Category: wine bar, tapas, italian, or dessert

Output:
wine bar


**Example 5:**

User review:
```
I couldn't resist stopping by for a sweet treat after hearing so much about their pastries. The croissants were buttery and flaky, and the cinnamon rolls were to die for. I ended up taking a box of assorted goodies home. This place is a must-visit for anyone with a sweet tooth!
```

Restaurant:
- Name: Sweet Crumbs
- Category: bakery, cafe, breakfast, or donuts

Output:
bakery


**Now, read the review and restaurant information below and identify the most relevant category:**

User review:
```
{review_text}
```

Restaurant:
- Name: {restaurant_name}
- Categories: {categories}

Output (Your answer must be either {categories}):"""

# Cost estimate
if args.openai_model.startswith("gpt-4.1"):
    encoding = tiktoken.get_encoding("o200k_base")
else:
    encoding = tiktoken.encoding_for_model(args.openai_model)
requests = []
num_tokens = 0
num_skipped = 0
for _, row in tqdm(df.iterrows(), total=len(df)):
    row["categories"] = [cat.strip().lower() for cat in row["categories"].split(", ")]
    if len(row["categories"]) == 1:
        num_skipped += 1
        continue
    categories = ", ".join(row["categories"][:-1]) + ", or " + row["categories"][-1]
    prompt = PROMPT_TEMPLATE.format(
        review_text=row["text"], restaurant_name=row["item_name"], categories=categories
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant. No prose."},
        {"role": "user", "content": prompt},
    ]
    if _ == 0:  # sanity check
        print(prompt)

    request = {
        "custom_id": row["review_id"],
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": args.openai_model,
            "messages": messages,
            "max_tokens": 1024,
            "temperature": 0.0,
            "seed": 0,
            "stop": ["\n"],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "category_classification_result",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "yelp_category": {
                                "type": "string",
                                "description": "The identified key Yelp category from the review.",
                                "enum": row["categories"],
                            }
                        },
                        "required": ["yelp_category"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
        },
    }
    requests.append(request)
    num_tokens += len(encoding.encode(prompt))

print(f"Skipped {num_skipped} reviews with only one category")
print(f"Write {len(requests)} requests to {args.path_output}")
print(f"Total number of tokens: {num_tokens}")
print(f"Estimated cost: ${num_tokens * PRICING[args.openai_model]:.4f}")

if args.dry_run:
    # Stop here if you only want to estimate the cost
    print("Dry run. No requests are sent.")
    exit()

# Create and send batch files
batches = [
    requests[i : i + MAX_NUM_REQUESTS]
    for i in range(0, len(requests), MAX_NUM_REQUESTS)
]
path_log = path_output = f"{args.path_output}.log"
print(f"Write logs to {path_log}")
for i, batch in enumerate(batches):
    path_output = f"{args.path_output}.batch{i}.jsonl"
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
        metadata={
            "description": f"identifying the key Yelp category: {args.path_reviews}"
        },
    )
    pprint(ret)
    with open(path_log, "a") as f:
        f.write(str(ret) + "\n")
