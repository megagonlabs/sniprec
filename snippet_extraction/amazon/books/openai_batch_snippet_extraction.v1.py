"""Use OpenAI API to extract snippets from Amazon book reviews.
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
    default="data/amazon_books/reviews.filtered-v1.jsonl.gz",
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
load_dotenv()
client = OpenAI()

# Read the review data
with gzip.open(args.path_reviews, "rt") as f:
    reviews = [json.loads(line) for line in tqdm(f, desc="Reading reviews")]
print(f"Read {len(reviews)} reviews from {args.path_reviews}")



PROMPT_TEMPLATE = """As a language genius, you are tasked with reading book reviews and extracting and summarizing atomic, simple, short and coherent sentences that contain factual descriptions or subjective opinions related to a specific aspect of the book. You should use multiple atomic propositions if the content is about several topics, but combine similar content into one proposition.

Ensure these sentences carry information that effectively help differentiate various books. If there is already a proposition with a similar meaning, ignore the redundant information. Ignore the irrelevant chatter, narratives and descriptions unrelated to the properties of the restaurant in the reviews. Try to use original texts from the reviews, but summarize them if they are verbose. Be sure to cover the whole review. Try to eliminate any references of "I" or "reviewer", but focus on "book". Follow the exemplar format to extract.

Analyze this review:
```
I purchased this book when it first came out.  I was initially pleased and made place mats by using one of the patterns. They came out well and I had no problems.  I recently completed a warp to make Serendipity, one of the more attractive patterns featured in the book. I reviewed the directions for threading but counting up the number of ends I would need and comparing the count with the pattern in the book I had a different count. I recounted several times and even tried several ways of adding things up but my end count remained the same. I assume that I misunderstood the sparse directions which were not clear. 
```

[
"The book provides patterns for projects like place mats.",
"The pattern 'Serendipity' is one of the more attractive options in the book.",
"Threading directions were sparse",
"Threading directions were unclear",
]

Analyze this review:
```
I found it difficult to find the information I needed.  The instructions were not particularly clear to me.
```

[
"It is difficult to find needed information.",
"Instructions were not clear."
]

Analyze this review:
```
The imagery in this book is so good that I actually slept with my light on a few times. I chose this book because I'm a fan of horror in general and the exorcist is one of my all time favorites. I didn't have high expectations of this book because the subjects been over done but this book reeled me in from the very beginning.
```

[
"The book's imagery is so scary that it caused a need to sleep with the light on.",
"The book has connection to the horror genre and similarity to The Exorcist, a classic favorite.",
"Despite the overdone subject, the book captivates from the very beginning."
]


Analyze this review:
```
Gorgeous coffee table book, chock full of absolutely amazing National Geographic photography. Beautiful landscapes, I particularly loved the northern lights since I am planning a trip to Iceland for 2019. This book would make an absolutely beautiful Christmas, Holiday, birthday, Mother's or Father's Day present for anyone who loves nature I have several NG books and each year they seem to get better and more spectacular!
```

[
"The book is a gorgeous coffee table book.",
"The book is filled with amazing National Geographic photography.",
"The book features beautiful landscapes.",
"The book features the northern lights.",
"The book is an ideal gift for nature lovers.",
"The book is an ideal gift for occasions like Christmas, holidays, birthdays, Mother's Day, or Father's Day.",
]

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
        metadata={"description": f"extract snippets from reviews: {args.path_reviews}"},
    )
    pprint(ret)
