"""Convert the review data from JSONL to Parquet format."""

import argparse
import gzip
import json

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument(
    "-r",
    "--reviews",
    dest="path_reviews",
    default="data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz",
    help="Path to the review JSONL file",
)
parser.add_argument(
    "-o",
    "--output",
    dest="path_output",
    default="data/yelp_philadelphia/reviews.filtered-v1.parquet",
    help="Path to the output Parquet file",
)
args = parser.parse_args()

with gzip.open(args.path_reviews, "rt") as f:
    reviews = [json.loads(line) for line in f]
print(f"Loaded {len(reviews)} reviews from {args.path_reviews}")

df = pd.DataFrame.from_records(reviews)
if "review_id" not in df.columns and "id" in df.columns:
    # rename column: id -> review_id
    df = df.rename(columns={"id": "review_id"})
df.set_index("review_id", inplace=True)

print(f"Saving {len(df)} reviews to {args.path_output}")
df.to_parquet(args.path_output)
