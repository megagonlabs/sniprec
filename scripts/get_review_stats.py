from pathlib import Path
import argparse
import pandas as pd

parser = argparse.ArgumentParser(description="Get review stats")
parser.add_argument(
    "-r",
    "--reviews",
    dest="path_reviews",
    type=Path,
    required=True,
    help="Path to reviews file",
)
args = parser.parse_args()

reviews = pd.read_parquet(args.path_reviews)
print(f"Read {len(reviews)} reviews from {args.path_reviews}")

# Stats: number of items, number of users, number of reviews
n_items = len(reviews["item_id"].unique())
n_users = len(reviews["user_id"].unique())
n_reviews = len(reviews)
print("number_of_items number_of_users number_of_reviews")
print(n_items, n_users, n_reviews)
