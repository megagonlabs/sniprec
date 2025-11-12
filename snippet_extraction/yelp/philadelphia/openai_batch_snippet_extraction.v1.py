"""Use OpenAI API to extract snippets from Yelp restaurant reviews.
"""

from itertools import chain
from multiprocessing import Pool
from pprint import pprint
import argparse
import gzip
import json

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
import tiktoken

# OpenAI parameters
PRICING = {
    "gpt-4.1-mini-2025-04-14": 0.2 / 1_000_000,
    "gpt-4o-mini-2024-07-18": 0.07 / 1_000_000,
    "gpt-4o-2024-11-20": 1.25 / 1_000_000,
}
MAX_NUM_REQUESTS = 25_000  # 50_000

parser = argparse.ArgumentParser()
parser.add_argument(
    "--reviews",
    dest="path_reviews",
    type=str,
    default="data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz",
    help="Review data file (.jsonl.gz)",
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
    "--dry-run",
    action="store_true",
    help="Only estimate the cost without sending the requests",
)
parser.add_argument("-j", "--jobs", type=int, default=1, help="Number of parallel jobs")
args = parser.parse_args()

# Set up OpenAI client
load_dotenv(override=True)
client = OpenAI()

# Read the review data
with gzip.open(args.path_reviews, "rt") as f:
    reviews = [json.loads(line) for line in tqdm(f, desc="Reading reviews")]
print(f"Read {len(reviews)} reviews from {args.path_reviews}")



PROMPT_TEMPLATE = """As a language genius, you are tasked with reading reviews about restaurants and extracting and summarizing atomic, simple, short and coherent sentences that contain factual descriptions or subjective opinions related to a specific aspect of the restaurants. You should use multiple atomic propositions if the content is about several topics, but combine similar content into one proposition.

Ensure these sentences carry information that effectively help differentiate various restaurants. If there is already a proposition with a similar meaning, ignore the redundant information. Ignore the irrelevant chatter, narratives and descriptions unrelated to the properties of the restaurant in the reviews. Try to use original texts from the reviews and but do summarize them if they are verbose. Be sure to cover the whole review. Try to eliminate any references of "I" or "reviewer", but focus on the restaurant itself. Follow the exemplar format to extract.

Analyze this review:
```
Perfect for a date or a family / friend gathering party. Staff all work hard and at a fast place i can't complain and its pet friendly!
```

```
[
    "This restaurant is perfect for a date.",
    "This restaurant is perfect for a family gathering.",
    "This restaurant is perfect for a friend gathering.",
    "Staff work hard and at a fast pace.",
    "This restaurant has a good vibe.",
    "This restaurant is pet-friendly."
]
```

Analyze this review:
```
We ordered classic hummus, chicken kebab. Our server Umut was great, very nice, provided great recommendations and gave us tea on the house. The kebab was very juicy, the pita breads tasted like homemade bread (in a good way), and the desserts are also great. The interior is also very beautiful.
```

```
[
    "Classic hummus is offered.",
    "Chicken kebab is offered.",
    "Servers are great and nice.",
    "Servers provide excellent recommendations.",
    "Server gives tea on the house.",
    "Kebab is very juicy.",
    "Pita bread tastes like homemade bread in a good way.",
    "Desserts are great.",
    "Interior is very beautiful."
]
```

Analyze this review:
```
This location is located at the side of Valley Fair and is probably my least favorite location. You order on the multiple kiosks that they have in the front. They have plenty of seating. Service was okay. The quality here isn't as good as other locations. When I received my shack burger, one side of the bun was cold. The size of the burger isn't that big either.The fries were nothing special, but at least the cheese helped it taste better. For it's price, the quality could definitely be better. I like Shake Shack but just not at this location.pants, but that's what I got.
```

```
[
    "Location is at the side of Valley Fair.",
    "Orders are placed on multiple kiosks in the front.",
    "Plenty of seating is available.",
    "Service was okay.",
    "Food quality here isn't as good as other locations.",
    "Shack burger has one side of the bun being cold.",
    "The burger isn't very big.",
    "The fries were nothing special.",
    "Cheese helped the fries taste better.",
    "Quality could be better considering the price."
]
```

Analyze this review:
```
We recently had another wonderful experience here. The food is always excellent, and over our 7-8 visits we've tried to explore different parts of the menu. This time our appetizer was the zucchini-feta fritters, which were piping hot and delicious, served with two sauces. Our entrees were a falafel plate, a Mediterranean bowl with added salmon, and a grilled swordfish plate. The falafel is very tasty, served with a large amount of hummus. We took almost half of the falafel home, as it's a generous serving. The swordfish was excellent, as was the bowl. The salmon was moist and delicious, and again a generously large serving.
```

```
[
    "Food is excellent.",
    "Zucchini-feta fritters are piping hot.",
    "Zucchini-feta fritters are delicious.",
    "Zucchini-feta fritters are served with two sauces.",
    "Falafel is very tasty.",
    "Falafel is served with a large amount of hummus.",
    "Falafel is a generous serving.",
    "The swordfish is excellent.",
    "The salmon is moist.",
    "The salmon is delicious.",
    "The salmon is a generously large serving.",
]
```

Analyze this review:
```
We'd like to give a special shout-out to Umut, our server. He always gives us a warm welcome, and we really enjoy his friendly and professional manner. Umut and the rest of the staff treats us like family. So, we highly recommend Hummus and we already look forward to our next visit!
```

```
[
    "The server gives a warm welcome and treats customers like family.",
    "The Server is friendly and professional.",
    "The restaurant is worth the next visit.",
    "The restaurant is highly recommended."
]
```

Analyze this review:
```
{review}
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
def prepare_request(reviews):
    batch_requests = []
    for review in reviews:
        review_id = review["id"]
        prompt = PROMPT_TEMPLATE.format(review=review["text"])

        messages = [
            {
                "role": "system",
                "content": "You're a helpful assistant. Only generate an answer to the question. No prose.",
            },
            {"role": "user", "content": prompt},
        ]

        request = {
            "custom_id": review_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": args.openai_model,
                "messages": messages,
                "max_tokens": 4000,
                "temperature": 0,
                "seed": 0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "propositions_list",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "propositions": {
                                    "type": "array",
                                    "description": "A list of propositions",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "sentence": {
                                                "type": "string",
                                                "description": "A simple short sentence about one specific aspect of information refined and extracted from the review text representing some factual information, or some subjective comments, which by definition are the simplest kind of statements representing the possession of a quality by some specific, individual thing. If Proposition is determined to be a factual description, it is typically a declarative statement that can be verified or proven to be true or false. If it is a subjective opinion, it is usually a statement that typically consists of two key components: a target aspect and a sentimental text about the target.",
                                            },
                                        },
                                        "required": ["sentence"],
                                        "additionalProperties": False,
                                    },
                                }
                            },
                            "required": ["propositions"],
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
print(f"Processing {len(reviews)} reviews with {num_workers} workers")
batches = [reviews[i : i + BATCH_SIZE] for i in range(0, len(reviews), BATCH_SIZE)]
with Pool(num_workers) as pool:
    requests = list(
        chain.from_iterable(
            tqdm(
                pool.imap(prepare_request, batches),
                total=len(batches),
                desc="Processing requests",
            )
        )
    )

# Drop None values
N = len(requests)
requests = [req for req in requests if req is not None]
num_skipped = N - len(requests)

# Write results and print cost estimate
num_tokens = sum(
    len(encoding.encode(req["body"]["messages"][1]["content"])) for req in tqdm(requests, desc="Counting tokens")
)

print(f"Skipped {num_skipped} items")
print(f"Total number of tokens: {num_tokens}")
print(f"Estimated cost: ${num_tokens * PRICING[args.openai_model]:.4f}")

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
        metadata={"description": f"extract snippets from reviews: {args.path_reviews}"},
    )
    pprint(ret)
