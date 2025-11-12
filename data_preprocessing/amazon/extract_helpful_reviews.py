"""Extract reviews with a verified purchase label and helpfulness votes from Amazon dataset."""

import argparse
import gzip
import json

from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument(
    "-i",
    "--input",
    dest="path_input",
    type=str,
    required=True,
    default="data/amazon_books/raw/Books.jsonl.gz",
    help="Input file",
)
parser.add_argument(
    "-o",
    "--output",
    dest="path_output",
    type=str,
    required=True,
    default="data/amazon_books/raw/Books.verified.helpful.jsonl.gz",
    help="Output file",
)
args = parser.parse_args()

print(f"Input: {args.path_input}")
print(f"Output: {args.path_output}")
counter_all = 0
counter = 0
with gzip.open(args.path_input, "rt") as f:
    with gzip.open(args.path_output, "wt") as fw:
        for line in tqdm(f):
            review = json.loads(line)
            counter_all += 1
            if (
                review.get("verified_purchase", False)
                and review.get("helpful_vote", 0) > 0
            ):
                counter += 1
                fw.write(line)
print(
    f"Exracted {counter}/{counter_all} reviews with verified purchase and helpful votes."
)
