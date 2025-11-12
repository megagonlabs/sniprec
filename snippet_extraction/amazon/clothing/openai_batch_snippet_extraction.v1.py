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



PROMPT_TEMPLATE = """As a language genius, you are tasked with reading reviews about clothing and extracting and summarizing atomic, simple, short and coherent sentences that contain factual descriptions or subjective opinions related to a specific aspect of the clothing products. You should use multiple atomic propositions if the content is about several topics, but combine similar content into one proposition.

Ensure these sentences carry information that effectively help differentiate various clothing products. If there is already a proposition with a similar meaning, ignore the redundant information. Ignore the irrelevant chatter, narratives and descriptions unrelated to the properties of the product in the reviews. Try to use original texts from the reviews and but do summarize them if they are verbose. Be sure to cover the whole review. Try to eliminate any references of "I" or "reviewer", but focus on the clothing product itself. Follow the exemplar format to extract.

Analyze this review:
```
I own the Austin Reed dartmouth blazer in every color in which they make it-- it is a staple of my business wardrobe. Well made, quality fabric, nicely tailored, classic lines, appropriate for a professional woman. (something that can be hard to find at times) It should be noted, however, that the periwinkle and raspberry colors are lovely, but the fabric and buttons are slightly different than the "classic" colors(lighter) and the linings and interfacings are not as substantial as the brown, navy, camel, red and ivory. It's still a good value, particularly as these are colors appropriate to warmer seasons and climates, but I was a bit surprised.
```

```
[
    "This product is Austin Reed dartmouth blazer.",
    "This clothing is well made, quality fabric, nicely tailored, classic lines.",
    "This clothes is appropriate for a professional woman.",
    "The fabric and buttons of periwinkle and raspberry colors are slightly different than the classic lighter colors.",
    "The linings of periwinkle and raspberry colors are not substantial as the brown, navy, camel, red and ivory.",
    "The periwinkle and raspberry colors are appropriate to warmer seasons and climates."
]
```

Analyze this review:
```
This is the second time I have bought this jacket. I wore the first one out! I am an attorney and it is becoming difficult to find tailored clothes to fit a mature woman. I plan to buy this jacket in some other colors now that I have the proper size. This is a great easy wearing piece for any professional woman young or old.
```

```
[
    "This jacket is worth bough the second time.",
    "This jacket is tailored clothes fit for a mature woman.",
    "This jacket is a great easy wearing piece for any professional woman young or old."
]
```

Analyze this review:
```
Dockers are Dockers, so that's not the problem. Just be sure you don't trust the images if you choose to buy these via Amazon. "Cafe," for example, should be "Coffee." Despite the fact that the image for "Cafe" shows a stone or very light gray color, "Cafe" is actually dark brown. So the product isn't defective, but IS misleading: I didn't want brown pants, but that's what I got.
```

[
    "The image of this product on Amazon is not trustworthy",
    "The image of this product is misleading.",
    "The brand is Dockers."
]

Analyze this review:
```
These pants attract and hold lint. It is the fabric that does it but black shows it the worst!
```

```
[
    "These pants attract and hold lint.",
    "These pants in black colors shows the worst aspect of attracting and holding lints."
]
```

Analyze this review:
```
I ordered this waist cincher because, although petite overall (5'4 & 107 lbs.), I have a very "straight" figure with little waist definition and I have always wanted more of an hourglass shape. I also have poor posture and occasional low back pain, and I have heard that a firm compression shaper could help with both of these things.I have had this shaper for several weeks now and have been wearing it on and off. I am giving it 4 stars because, while you are wearing it, it truly does fulfill its promise of changing your shape. For the first time in my 30+ years, I have curves!! While wearing it, it makes an instant and very noticeable difference in the way I look. It also feels good on my low back because it holds me in proper alignment. For me, that is the biggest reason for wearing it and I would use it for this reason alone. I cannot speak to whether it would make any permanent difference in one's shape/weight because I am not using it for that purpose and currently only wear it a few times per week. That is also why I am not giving it 5 stars--because I know that expectation of permanent results is there for some people with respect to this product and I personally don't have that answer. I therefore reserve one star.Another reason I chose to write this review is to help with accurate sizing. The smallest point of my natural waist runs between 25 and 26 inches depending on "the time of the month" and I ordered the Extra Small (designed for natural waists 25-27 inches). It was definitely the correct size. I can fasten the outer set of eyelets with minimal difficulty but have no desire as of yet to attempt the inner set of eyelets (which, honestly, would be daunting;-). I understand that the idea is to eventually be able to fasten the inner set of eyelets with minimal difficulty after consistently wearing this product for awhile on a daily basis. Also, for reference, upon fastening the outer set of eyelets, my waist is reduced by exactly 1 inch. I hope this helps.
```

```
[
    "This waist cincher can create an hourglass shape.",
    "This product helps improve posture and alleviate low back pain.",
    "This shaper changes the shape significantly when worn.",
    "This waist cincher provides curves.",
    "The waist cincher makes an instant and very noticeable difference in the way a person look when wearing it.",
    "This product helps with proper alignment of the low back.",
    "The expectation of permanent results might not be achievable.",
    "The correct size for waist cincher is Extra Small for waist 25-27 inches.",
    "This waist cincher reduces the waist by exactly 1 inch when the outer set of eyelets is fastened."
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
    len(encoding.encode(req["body"]["messages"][1]["content"])) for req in requests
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
